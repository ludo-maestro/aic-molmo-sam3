#
#  CheatCode fork that dumps per-step observations + ground-truth TFs to disk
#  for offline benchmarking of VLM-based (Molmo / SAM 3) pose tracking against
#  the ground-truth TF that CheatCode would otherwise rely on.
#
#  Output layout (one subtree per insert_cable invocation):
#
#    $AIC_DC_OUTPUT_DIR/
#        trial_{NNN}_{YYYYMMDD_HHMMSS}/
#            task.json          # cable/plug/port names + derived TF frame ids
#            cam_info.json      # left/center/right CameraInfo (K, D, P, R)
#            step_{KKKKK}/
#                left.png
#                center.png
#                right.png
#                state.npz      # joint_states, wrench, tcp/plug/port poses
#
#  Env vars:
#    AIC_DC_OUTPUT_DIR  default ~/cheat_code_trial_data_collection
#    AIC_DC_STRIDE      default 1 (save every Nth step; set higher to thin)
#
#  Run with:
#    pixi run ros2 run aic_model aic_model --ros-args \
#        -p use_sim_time:=true \
#        -p policy:=aic_example_policies.ros.CheatCodeDataCollector
#  (eval must be launched with ground_truth:=true)
#

import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image as PILImage

from aic_model.policy import (
    GetObservationCallback,
    MoveRobotCallback,
    Policy,
    SendFeedbackCallback,
)
from aic_task_interfaces.msg import Task
from geometry_msgs.msg import Point, Pose, Quaternion, Transform
from rclpy.duration import Duration
from rclpy.time import Time
from tf2_ros import TransformException
from transforms3d._gohlketransforms import quaternion_multiply, quaternion_slerp


def _image_to_numpy(msg):
    """Convert sensor_msgs/Image → HxWx3 uint8 RGB numpy array.

    Always returns a fresh copy so the buffer is safe to hand off to another
    thread (ROS may reuse msg.data between callbacks).
    """
    h, w = msg.height, msg.width
    enc = msg.encoding.lower()
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if enc == "rgb8":
        return buf.reshape(h, w, 3).copy()
    if enc == "bgr8":
        return buf.reshape(h, w, 3)[:, :, ::-1].copy()
    if enc == "rgba8":
        return buf.reshape(h, w, 4)[:, :, :3].copy()
    if enc == "bgra8":
        return buf.reshape(h, w, 4)[:, :, [2, 1, 0]].copy()
    if enc == "mono8":
        return buf.reshape(h, w).copy()
    raise ValueError(f"unsupported image encoding: {msg.encoding}")


def _camera_info_to_dict(msg):
    return {
        "frame_id": msg.header.frame_id,
        "height": int(msg.height),
        "width": int(msg.width),
        "distortion_model": msg.distortion_model,
        "D": list(msg.d),
        "K": list(msg.k),
        "R": list(msg.r),
        "P": list(msg.p),
    }


def _transform_to_vec(t: Transform):
    # xyz + quat(w,x,y,z) to match CheatCode's quaternion ordering.
    return [
        t.translation.x, t.translation.y, t.translation.z,
        t.rotation.w, t.rotation.x, t.rotation.y, t.rotation.z,
    ]


class CheatCodeDataCollector(Policy):
    def __init__(self, parent_node):
        super().__init__(parent_node)
        self._tip_x_error_integrator = 0.0
        self._tip_y_error_integrator = 0.0
        self._max_integrator_windup = 0.05
        self._task = None

        default_out = os.path.expanduser("~/cheat_code_trial_data_collection")
        self._out_base = Path(os.environ.get("AIC_DC_OUTPUT_DIR", default_out))
        self._stride = max(1, int(os.environ.get("AIC_DC_STRIDE", "1")))
        self._out_base.mkdir(parents=True, exist_ok=True)
        self._trial_idx = 0
        self._step_idx = 0
        self._trial_dir = None
        self._cam_info_written = False

        # Async writer pool. The main control loop only copies image buffers
        # + assembles the state dict (microseconds) and hands the work off via
        # a bounded queue; background threads handle PNG encoding + savez.
        n_workers = max(1, int(os.environ.get("AIC_DC_WORKERS", "2")))
        self._queue = queue.Queue(maxsize=max(8, int(os.environ.get("AIC_DC_QUEUE", "64"))))
        self._writer_threads = [
            threading.Thread(
                target=self._writer_loop, name=f"dc-writer-{i}", daemon=True
            )
            for i in range(n_workers)
        ]
        for t in self._writer_threads:
            t.start()

        self.get_logger().info(
            f"CheatCodeDataCollector: out={self._out_base} "
            f"stride={self._stride} workers={n_workers} queue_max={self._queue.maxsize}"
        )

    def _writer_loop(self):
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                step_dir, images, state = item
                try:
                    step_dir.mkdir(parents=True, exist_ok=True)
                    for name, arr in images.items():
                        PILImage.fromarray(arr).save(step_dir / f"{name}.png")
                    np.savez_compressed(step_dir / "state.npz", **state)
                except Exception as ex:  # noqa: BLE001
                    print(
                        f"[DC writer] {step_dir.name} error: {ex}",
                        file=sys.stderr,
                        flush=True,
                    )
            finally:
                self._queue.task_done()

    # ---- TF + geometry helpers (copied from CheatCode) ----

    def _wait_for_tf(self, target_frame, source_frame, timeout_sec=10.0):
        start = self.time_now()
        timeout = Duration(seconds=timeout_sec)
        attempt = 0
        while (self.time_now() - start) < timeout:
            try:
                self._parent_node._tf_buffer.lookup_transform(
                    target_frame, source_frame, Time()
                )
                return True
            except TransformException:
                if attempt % 20 == 0:
                    self.get_logger().info(
                        f"Waiting for transform '{source_frame}' -> '{target_frame}'... "
                        f"-- are you running eval with `ground_truth:=true`?"
                    )
                attempt += 1
                self.sleep_for(0.1)
        self.get_logger().error(
            f"Transform '{source_frame}' not available after {timeout_sec}s"
        )
        return False

    def calc_gripper_pose(
        self,
        port_transform: Transform,
        slerp_fraction=1.0,
        position_fraction=1.0,
        z_offset=0.1,
        reset_xy_integrator=False,
    ) -> Pose:
        q_port = (
            port_transform.rotation.w,
            port_transform.rotation.x,
            port_transform.rotation.y,
            port_transform.rotation.z,
        )
        plug_tf = self._parent_node._tf_buffer.lookup_transform(
            "base_link",
            f"{self._task.cable_name}/{self._task.plug_name}_link",
            Time(),
        )
        q_plug = (
            plug_tf.transform.rotation.w,
            plug_tf.transform.rotation.x,
            plug_tf.transform.rotation.y,
            plug_tf.transform.rotation.z,
        )
        q_plug_inv = (-q_plug[0], q_plug[1], q_plug[2], q_plug[3])
        q_diff = quaternion_multiply(q_port, q_plug_inv)
        gripper_tf = self._parent_node._tf_buffer.lookup_transform(
            "base_link", "gripper/tcp", Time()
        )
        q_gripper = (
            gripper_tf.transform.rotation.w,
            gripper_tf.transform.rotation.x,
            gripper_tf.transform.rotation.y,
            gripper_tf.transform.rotation.z,
        )
        q_gripper_target = quaternion_multiply(q_diff, q_gripper)
        q_gripper_slerp = quaternion_slerp(q_gripper, q_gripper_target, slerp_fraction)

        gripper_xyz = (
            gripper_tf.transform.translation.x,
            gripper_tf.transform.translation.y,
            gripper_tf.transform.translation.z,
        )
        port_xy = (port_transform.translation.x, port_transform.translation.y)
        plug_xyz = (
            plug_tf.transform.translation.x,
            plug_tf.transform.translation.y,
            plug_tf.transform.translation.z,
        )
        plug_tip_gripper_offset = (
            gripper_xyz[0] - plug_xyz[0],
            gripper_xyz[1] - plug_xyz[1],
            gripper_xyz[2] - plug_xyz[2],
        )

        tip_x_error = port_xy[0] - plug_xyz[0]
        tip_y_error = port_xy[1] - plug_xyz[1]
        if reset_xy_integrator:
            self._tip_x_error_integrator = 0.0
            self._tip_y_error_integrator = 0.0
        else:
            self._tip_x_error_integrator = np.clip(
                self._tip_x_error_integrator + tip_x_error,
                -self._max_integrator_windup,
                self._max_integrator_windup,
            )
            self._tip_y_error_integrator = np.clip(
                self._tip_y_error_integrator + tip_y_error,
                -self._max_integrator_windup,
                self._max_integrator_windup,
            )

        i_gain = 0.15
        target_x = port_xy[0] + i_gain * self._tip_x_error_integrator
        target_y = port_xy[1] + i_gain * self._tip_y_error_integrator
        target_z = port_transform.translation.z + z_offset - plug_tip_gripper_offset[2]
        blend_xyz = (
            position_fraction * target_x + (1.0 - position_fraction) * gripper_xyz[0],
            position_fraction * target_y + (1.0 - position_fraction) * gripper_xyz[1],
            position_fraction * target_z + (1.0 - position_fraction) * gripper_xyz[2],
        )
        return Pose(
            position=Point(x=blend_xyz[0], y=blend_xyz[1], z=blend_xyz[2]),
            orientation=Quaternion(
                w=q_gripper_slerp[0],
                x=q_gripper_slerp[1],
                y=q_gripper_slerp[2],
                z=q_gripper_slerp[3],
            ),
        )

    # ---- Data collection ----

    def _begin_trial(self, task: Task):
        self._trial_idx += 1
        self._step_idx = 0
        self._cam_info_written = False
        self._trial_dir = self._out_base / f"trial_{self._trial_idx:03d}"
        self._trial_dir.mkdir(parents=True, exist_ok=True)

        plug_frame = f"{task.cable_name}/{task.plug_name}_link"
        port_frame = f"task_board/{task.target_module_name}/{task.port_name}_link"
        meta = {
            "id": task.id,
            "cable_type": task.cable_type,
            "cable_name": task.cable_name,
            "plug_type": task.plug_type,
            "plug_name": task.plug_name,
            "port_type": task.port_type,
            "port_name": task.port_name,
            "target_module_name": task.target_module_name,
            "time_limit": int(task.time_limit),
            "plug_frame": plug_frame,
            "port_frame": port_frame,
            "base_frame": "base_link",
            "tcp_frame": "gripper/tcp",
            "stride": self._stride,
        }
        (self._trial_dir / "task.json").write_text(json.dumps(meta, indent=2))
        self.get_logger().info(f"[DC] trial_dir={self._trial_dir}")

    def _dump_step(self, get_observation: GetObservationCallback):
        if self._trial_dir is None:
            return
        if (self._step_idx % self._stride) != 0:
            self._step_idx += 1
            return
        try:
            obs = get_observation()
        except Exception as ex:
            self.get_logger().warn(f"[DC] get_observation failed: {ex}")
            self._step_idx += 1
            return
        if obs is None:
            self._step_idx += 1
            return

        if not self._cam_info_written:
            cam_info = {
                "left": _camera_info_to_dict(obs.left_camera_info),
                "center": _camera_info_to_dict(obs.center_camera_info),
                "right": _camera_info_to_dict(obs.right_camera_info),
            }
            (self._trial_dir / "cam_info.json").write_text(json.dumps(cam_info, indent=2))
            self._cam_info_written = True

        step_dir = self._trial_dir / f"step_{self._step_idx:05d}"
        try:
            images = {
                "left": _image_to_numpy(obs.left_image),
                "center": _image_to_numpy(obs.center_image),
                "right": _image_to_numpy(obs.right_image),
            }
        except Exception as ex:
            self.get_logger().warn(f"[DC] image decode failed @ step {self._step_idx}: {ex}")
            self._step_idx += 1
            return

        state = {
            "stamp_sec": np.int64(obs.center_image.header.stamp.sec),
            "stamp_nanosec": np.int64(obs.center_image.header.stamp.nanosec),
            "joint_names": np.array(list(obs.joint_states.name)),
            "joint_positions": np.asarray(obs.joint_states.position, dtype=np.float64),
            "joint_velocities": np.asarray(obs.joint_states.velocity, dtype=np.float64),
            "joint_efforts": np.asarray(obs.joint_states.effort, dtype=np.float64),
            "wrench": np.array(
                [
                    obs.wrist_wrench.wrench.force.x,
                    obs.wrist_wrench.wrench.force.y,
                    obs.wrist_wrench.wrench.force.z,
                    obs.wrist_wrench.wrench.torque.x,
                    obs.wrist_wrench.wrench.torque.y,
                    obs.wrist_wrench.wrench.torque.z,
                ],
                dtype=np.float64,
            ),
        }
        plug_frame = f"{self._task.cable_name}/{self._task.plug_name}_link"
        port_frame = (
            f"task_board/{self._task.target_module_name}/{self._task.port_name}_link"
        )
        for frame, key in [
            ("gripper/tcp", "tcp_pose"),
            (plug_frame, "plug_pose_gt"),
            (port_frame, "port_pose_gt"),
        ]:
            try:
                tf = self._parent_node._tf_buffer.lookup_transform(
                    "base_link", frame, Time()
                )
                state[key] = np.asarray(_transform_to_vec(tf.transform), dtype=np.float64)
            except TransformException:
                state[key] = np.full(7, np.nan, dtype=np.float64)

        for name, cam_info in [
            ("left", obs.left_camera_info),
            ("center", obs.center_camera_info),
            ("right", obs.right_camera_info),
        ]:
            cam_frame = cam_info.header.frame_id
            state[f"{name}_cam_frame"] = np.array(cam_frame)
            try:
                tf = self._parent_node._tf_buffer.lookup_transform(
                    "base_link", cam_frame, Time()
                )
                state[f"{name}_cam_pose"] = np.asarray(
                    _transform_to_vec(tf.transform), dtype=np.float64
                )
            except TransformException:
                state[f"{name}_cam_pose"] = np.full(7, np.nan, dtype=np.float64)

        # Hand off to background writers; falls back to inline write if the
        # queue is saturated so we never drop frames silently.
        try:
            self._queue.put_nowait((step_dir, images, state))
        except queue.Full:
            self.get_logger().warn(
                f"[DC] writer queue full @ step {self._step_idx} — writing inline"
            )
            step_dir.mkdir(parents=True, exist_ok=True)
            for name, arr in images.items():
                PILImage.fromarray(arr).save(step_dir / f"{name}.png")
            np.savez_compressed(step_dir / "state.npz", **state)
        self._step_idx += 1

    # ---- Main entry ----

    def insert_cable(
        self,
        task: Task,
        get_observation: GetObservationCallback,
        move_robot: MoveRobotCallback,
        send_feedback: SendFeedbackCallback,
    ):
        self.get_logger().info(f"CheatCodeDataCollector.insert_cable() task: {task}")
        self._task = task
        self._begin_trial(task)

        port_frame = f"task_board/{task.target_module_name}/{task.port_name}_link"
        cable_tip_frame = f"{task.cable_name}/{task.plug_name}_link"
        for frame in [port_frame, cable_tip_frame]:
            if not self._wait_for_tf("base_link", frame):
                return False

        try:
            port_tf = self._parent_node._tf_buffer.lookup_transform(
                "base_link", port_frame, Time()
            )
        except TransformException as ex:
            self.get_logger().error(f"Could not look up port transform: {ex}")
            return False
        port_transform = port_tf.transform

        z_offset = 0.2

        # Approach: smoothly interpolate from current pose to a pose above port.
        for t in range(0, 100):
            interp_fraction = t / 100.0
            try:
                self.set_pose_target(
                    move_robot=move_robot,
                    pose=self.calc_gripper_pose(
                        port_transform,
                        slerp_fraction=interp_fraction,
                        position_fraction=interp_fraction,
                        z_offset=z_offset,
                        reset_xy_integrator=True,
                    ),
                )
            except TransformException as ex:
                self.get_logger().warn(f"TF lookup failed during interpolation: {ex}")
            self._dump_step(get_observation)
            self.sleep_for(0.05)

        # Descend until the cable is inserted into the port.
        while z_offset >= -0.015:
            z_offset -= 0.0005
            self.get_logger().info(f"z_offset: {z_offset:0.5}")
            try:
                self.set_pose_target(
                    move_robot=move_robot,
                    pose=self.calc_gripper_pose(port_transform, z_offset=z_offset),
                )
            except TransformException as ex:
                self.get_logger().warn(f"TF lookup failed during insertion: {ex}")
            self._dump_step(get_observation)
            self.sleep_for(0.05)

        self.get_logger().info("Waiting for connector to stabilize...")
        self.sleep_for(5.0)
        self._dump_step(get_observation)

        # Drain queued writes before returning so the engine doesn't tear down
        # the trial environment while we still have pending images to save.
        drain_start = time.time()
        self._queue.join()
        self.get_logger().info(
            f"CheatCodeDataCollector.insert_cable() exiting. "
            f"Saved {self._step_idx} steps to {self._trial_dir} "
            f"(queue drain {time.time() - drain_start:0.2f}s)"
        )
        return True
