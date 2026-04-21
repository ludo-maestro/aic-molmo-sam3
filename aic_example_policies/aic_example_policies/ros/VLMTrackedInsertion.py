#
#  VLM-based drop-in replacement for CheatCode's ground-truth TF lookups.
#
#  CheatCode depends on two simulator-provided TF frames that are NOT available
#  in real evaluation:
#     task_board/{module}/{port}_link   (port pose, fixed for the trial)
#     {cable}/{plug}_link               (plug pose, moves with gripper)
#
#  This policy estimates those poses from the 3 RGB cameras using a pluggable
#  PoseEstimator (Molmo + SAM 3 in the intended deployment). The expensive VLM
#  is invoked ONLY at the start of insert_cable:
#     - port_pose: detected once (port is rigidly on the task_board → static)
#     - plug_in_gripper: detected once (plug is rigidly held by gripper →
#       plug_pose(t) = gripper_tcp_pose(t) ⊗ plug_in_gripper, and gripper/tcp
#       is always available from robot kinematics, not a cheat).
#
#  After that, the control loop is identical to CheatCode and requires zero
#  VLM calls per step.
#
#  The PoseEstimator is injected via AIC_VLM_ESTIMATOR env var:
#     tf    — TFPoseEstimator (uses /tf; identical to CheatCode; sanity check)
#     http  — HttpVLMPoseEstimator (POST to $AIC_VLM_URL; JSON in/out)
#
#  Run with:
#    pixi run ros2 run aic_model aic_model --ros-args \
#        -p use_sim_time:=true \
#        -p policy:=aic_example_policies.ros.VLMTrackedInsertion
#

from __future__ import annotations

import json
import os
import urllib.request
from typing import Protocol

import numpy as np

from aic_model.policy import (
    GetObservationCallback,
    MoveRobotCallback,
    Policy,
    SendFeedbackCallback,
)
from aic_model_interfaces.msg import Observation
from aic_task_interfaces.msg import Task
from geometry_msgs.msg import Point, Pose, Quaternion, Transform, Vector3
from rclpy.duration import Duration
from rclpy.time import Time
from tf2_ros import TransformException
from transforms3d._gohlketransforms import (
    quaternion_from_matrix,
    quaternion_matrix,
    quaternion_multiply,
    quaternion_slerp,
)


# ---- Small pose utilities ---------------------------------------------------


def _transform_from_vec(xyz_wxyz: np.ndarray) -> Transform:
    return Transform(
        translation=Vector3(
            x=float(xyz_wxyz[0]), y=float(xyz_wxyz[1]), z=float(xyz_wxyz[2])
        ),
        rotation=Quaternion(
            w=float(xyz_wxyz[3]),
            x=float(xyz_wxyz[4]),
            y=float(xyz_wxyz[5]),
            z=float(xyz_wxyz[6]),
        ),
    )


def _transform_to_mat(t: Transform) -> np.ndarray:
    """4x4 homogeneous matrix for a Transform (quat order w,x,y,z)."""
    m = quaternion_matrix(
        (t.rotation.w, t.rotation.x, t.rotation.y, t.rotation.z)
    )
    m[0, 3] = t.translation.x
    m[1, 3] = t.translation.y
    m[2, 3] = t.translation.z
    return m


def _mat_to_transform(m: np.ndarray) -> Transform:
    q = quaternion_from_matrix(m)  # (w, x, y, z)
    return Transform(
        translation=Vector3(x=float(m[0, 3]), y=float(m[1, 3]), z=float(m[2, 3])),
        rotation=Quaternion(
            w=float(q[0]), x=float(q[1]), y=float(q[2]), z=float(q[3])
        ),
    )


def _image_to_numpy(msg) -> np.ndarray:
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
        return np.repeat(buf.reshape(h, w, 1), 3, axis=2).copy()
    raise ValueError(f"unsupported image encoding: {msg.encoding}")


# ---- PoseEstimator interface + implementations -----------------------------


class PoseEstimator(Protocol):
    """Estimate a 3D pose (in base_link frame) for a semantic target.

    target: one of "port" or "plug"
    context: dict with task metadata (cable_name, plug_name, port_name,
             target_module_name, ...)
    obs: Observation (3 images + 3 CameraInfo + joint states + wrench)
    cam_poses_base: dict name -> 4x4 np.array (base_link <- camera_frame)

    Returns a Transform in base_link frame, or None if detection failed.
    """

    def estimate(
        self,
        target: str,
        context: dict,
        obs: Observation,
        cam_poses_base: dict,
    ) -> Transform | None: ...


class TFPoseEstimator:
    """Baseline estimator that reads ground-truth TFs. Useful for sanity-check.

    Using this yields behavior identical to CheatCode (same approach + descend
    loop, same TF source). It verifies that the rest of the pipeline (cached
    port, plug-in-gripper, control logic) is sound before swapping in the VLM.
    """

    def __init__(self, tf_buffer):
        self._tf_buffer = tf_buffer

    def estimate(self, target, context, obs, cam_poses_base):
        if target == "port":
            frame = (
                f"task_board/{context['target_module_name']}/"
                f"{context['port_name']}_link"
            )
        elif target == "plug":
            frame = f"{context['cable_name']}/{context['plug_name']}_link"
        else:
            raise ValueError(f"unknown target: {target}")
        try:
            return self._tf_buffer.lookup_transform(
                "base_link", frame, Time()
            ).transform
        except TransformException:
            return None


class HttpVLMPoseEstimator:
    """POSTs the 3 images + cam intrinsics/extrinsics to a running VLM server.

    Expected server contract (you implement this in vlm-sandbox):
        POST $AIC_VLM_URL/estimate
        body: {
            "target": "port"|"plug",
            "context": {"cable_name":..., "plug_name":..., "port_name":...,
                         "target_module_name":...},
            "cameras": [
                {"name":"left","image_b64":..., "K":[9], "D":[...],
                 "T_base_cam":[16]}, ...
            ]
        }
        response: {"pose": [x,y,z,qw,qx,qy,qz]}  # base_link frame
                  or {"pose": null, "reason": "..."}

    Keep Molmo loaded persistently in the server; cold-loading per request
    will blow the 30 s aic_engine timeout.
    """

    def __init__(self, url: str):
        self._url = url.rstrip("/")

    @staticmethod
    def _encode_image(img_msg) -> str:
        import base64
        import io

        from PIL import Image as PILImage

        arr = _image_to_numpy(img_msg)
        buf = io.BytesIO()
        PILImage.fromarray(arr).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def estimate(self, target, context, obs, cam_poses_base):
        cams = []
        for name, info in [
            ("left", obs.left_camera_info),
            ("center", obs.center_camera_info),
            ("right", obs.right_camera_info),
        ]:
            img_msg = getattr(obs, f"{name}_image")
            T = cam_poses_base.get(name)
            if T is None:
                return None
            cams.append(
                {
                    "name": name,
                    "image_b64": self._encode_image(img_msg),
                    "K": list(info.k),
                    "D": list(info.d),
                    "P": list(info.p),
                    "T_base_cam": T.flatten().tolist(),
                }
            )
        body = json.dumps(
            {"target": target, "context": context, "cameras": cams}
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self._url}/estimate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                out = json.loads(resp.read())
        except Exception:
            return None
        pose = out.get("pose")
        if pose is None:
            return None
        return _transform_from_vec(np.asarray(pose, dtype=np.float64))


def _make_estimator(node, tf_buffer) -> PoseEstimator:
    kind = os.environ.get("AIC_VLM_ESTIMATOR", "tf").lower()
    if kind == "tf":
        return TFPoseEstimator(tf_buffer)
    if kind == "http":
        url = os.environ.get("AIC_VLM_URL", "http://127.0.0.1:8000")
        return HttpVLMPoseEstimator(url)
    raise ValueError(
        f"AIC_VLM_ESTIMATOR={kind!r} not supported; use 'tf' or 'http'"
    )


# ---- Policy ----------------------------------------------------------------


class VLMTrackedInsertion(Policy):
    # Observation pose used for port detection — TCP hovering above the
    # task_board with the gripper looking roughly straight down. Matches
    # WaveArm's "looking down" pose (x=-0.4, y=0.45, z=0.25, quat flipping
    # Z axis).
    PORT_OBS_POSE = Pose(
        position=Point(x=-0.4, y=0.45, z=0.30),
        orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0),
    )
    # Settle time after commanding an observation pose, before grabbing images.
    OBS_SETTLE_SEC = 2.0

    def __init__(self, parent_node):
        super().__init__(parent_node)
        self._tip_x_error_integrator = 0.0
        self._tip_y_error_integrator = 0.0
        self._max_integrator_windup = 0.05
        self._task = None

        self._estimator = _make_estimator(
            parent_node, parent_node._tf_buffer
        )
        self.get_logger().info(
            f"VLMTrackedInsertion: estimator={type(self._estimator).__name__}"
        )
        # Cached values populated during the detection phase.
        self._port_transform: Transform | None = None
        self._plug_in_gripper_mat: np.ndarray | None = None

    # ---- helpers -----------------------------------------------------------

    def _lookup_base_cam_poses(self, obs: Observation) -> dict:
        """Return {name: 4x4 np.ndarray} for base_link <- camera_frame."""
        out = {}
        for name, info in [
            ("left", obs.left_camera_info),
            ("center", obs.center_camera_info),
            ("right", obs.right_camera_info),
        ]:
            try:
                tf = self._parent_node._tf_buffer.lookup_transform(
                    "base_link", info.header.frame_id, Time()
                )
                out[name] = _transform_to_mat(tf.transform)
            except TransformException:
                out[name] = None
        return out

    def _gripper_tcp_mat(self) -> np.ndarray | None:
        try:
            tf = self._parent_node._tf_buffer.lookup_transform(
                "base_link", "gripper/tcp", Time()
            )
            return _transform_to_mat(tf.transform)
        except TransformException:
            return None

    def _estimate_port(self, get_observation) -> Transform | None:
        obs = get_observation()
        if obs is None:
            return None
        cam_poses = self._lookup_base_cam_poses(obs)
        ctx = self._task_context()
        return self._estimator.estimate("port", ctx, obs, cam_poses)

    def _estimate_plug_in_gripper(self, get_observation) -> np.ndarray | None:
        obs = get_observation()
        if obs is None:
            return None
        cam_poses = self._lookup_base_cam_poses(obs)
        ctx = self._task_context()
        plug_tf = self._estimator.estimate("plug", ctx, obs, cam_poses)
        if plug_tf is None:
            return None
        grip = self._gripper_tcp_mat()
        if grip is None:
            return None
        plug_mat = _transform_to_mat(plug_tf)
        # plug_pose_base = gripper_pose_base * plug_in_gripper
        #   => plug_in_gripper = inv(gripper) * plug
        return np.linalg.inv(grip) @ plug_mat

    def _current_plug_transform(self) -> Transform | None:
        """Plug pose in base_link from cached plug-in-gripper + live gripper."""
        if self._plug_in_gripper_mat is None:
            return None
        grip = self._gripper_tcp_mat()
        if grip is None:
            return None
        return _mat_to_transform(grip @ self._plug_in_gripper_mat)

    def _task_context(self) -> dict:
        return {
            "cable_name": self._task.cable_name,
            "cable_type": self._task.cable_type,
            "plug_name": self._task.plug_name,
            "plug_type": self._task.plug_type,
            "port_name": self._task.port_name,
            "port_type": self._task.port_type,
            "target_module_name": self._task.target_module_name,
        }

    # ---- CheatCode-style control (identical math, VLM-backed inputs) -------

    def calc_gripper_pose(
        self,
        port_transform: Transform,
        slerp_fraction=1.0,
        position_fraction=1.0,
        z_offset=0.1,
        reset_xy_integrator=False,
    ) -> Pose | None:
        plug_tf = self._current_plug_transform()
        if plug_tf is None:
            return None
        grip = self._gripper_tcp_mat()
        if grip is None:
            return None

        q_port = (
            port_transform.rotation.w,
            port_transform.rotation.x,
            port_transform.rotation.y,
            port_transform.rotation.z,
        )
        q_plug = (
            plug_tf.rotation.w,
            plug_tf.rotation.x,
            plug_tf.rotation.y,
            plug_tf.rotation.z,
        )
        q_plug_inv = (-q_plug[0], q_plug[1], q_plug[2], q_plug[3])
        q_diff = quaternion_multiply(q_port, q_plug_inv)
        q_gripper = quaternion_from_matrix(grip)  # (w, x, y, z)
        q_gripper_target = quaternion_multiply(q_diff, q_gripper)
        q_gripper_slerp = quaternion_slerp(
            q_gripper, q_gripper_target, slerp_fraction
        )

        gripper_xyz = (grip[0, 3], grip[1, 3], grip[2, 3])
        port_xy = (port_transform.translation.x, port_transform.translation.y)
        plug_xyz = (plug_tf.translation.x, plug_tf.translation.y, plug_tf.translation.z)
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
            self._tip_x_error_integrator = float(
                np.clip(
                    self._tip_x_error_integrator + tip_x_error,
                    -self._max_integrator_windup,
                    self._max_integrator_windup,
                )
            )
            self._tip_y_error_integrator = float(
                np.clip(
                    self._tip_y_error_integrator + tip_y_error,
                    -self._max_integrator_windup,
                    self._max_integrator_windup,
                )
            )

        i_gain = 0.15
        target_x = port_xy[0] + i_gain * self._tip_x_error_integrator
        target_y = port_xy[1] + i_gain * self._tip_y_error_integrator
        target_z = (
            port_transform.translation.z + z_offset - plug_tip_gripper_offset[2]
        )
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

    # ---- Entry point -------------------------------------------------------

    def insert_cable(
        self,
        task: Task,
        get_observation: GetObservationCallback,
        move_robot: MoveRobotCallback,
        send_feedback: SendFeedbackCallback,
    ) -> bool:
        self.get_logger().info(
            f"VLMTrackedInsertion.insert_cable() task: {task}"
        )
        self._task = task
        self._tip_x_error_integrator = 0.0
        self._tip_y_error_integrator = 0.0

        # 1. Move to a pose where the task board is clearly visible.
        send_feedback("moving to port observation pose")
        self.set_pose_target(move_robot=move_robot, pose=self.PORT_OBS_POSE)
        self.sleep_for(self.OBS_SETTLE_SEC)

        # 2. Detect port (static for the rest of the trial).
        send_feedback("VLM: estimating port pose")
        for attempt in range(3):
            port_tf = self._estimate_port(get_observation)
            if port_tf is not None:
                break
            self.get_logger().warn(f"port estimate returned None (try {attempt+1})")
            self.sleep_for(0.5)
        if port_tf is None:
            self.get_logger().error("VLM port estimation failed; aborting trial")
            return False
        self._port_transform = port_tf

        # 3. Calibrate plug-in-gripper offset (also from VLM). Plug is held
        #    rigidly by gripper, so this is a one-shot calibration — from
        #    here we derive plug pose from live gripper TF.
        send_feedback("VLM: calibrating plug-in-gripper offset")
        for attempt in range(3):
            plug_ing = self._estimate_plug_in_gripper(get_observation)
            if plug_ing is not None:
                break
            self.get_logger().warn(f"plug estimate returned None (try {attempt+1})")
            self.sleep_for(0.5)
        if plug_ing is None:
            self.get_logger().error("VLM plug estimation failed; aborting trial")
            return False
        self._plug_in_gripper_mat = plug_ing

        # 4. CheatCode's approach + descend control loop, unchanged math.
        send_feedback("approaching port")
        z_offset = 0.2
        for t in range(0, 100):
            interp_fraction = t / 100.0
            pose = self.calc_gripper_pose(
                self._port_transform,
                slerp_fraction=interp_fraction,
                position_fraction=interp_fraction,
                z_offset=z_offset,
                reset_xy_integrator=True,
            )
            if pose is not None:
                self.set_pose_target(move_robot=move_robot, pose=pose)
            self.sleep_for(0.05)

        send_feedback("inserting")
        while z_offset >= -0.015:
            z_offset -= 0.0005
            self.get_logger().info(f"z_offset: {z_offset:0.5}")
            pose = self.calc_gripper_pose(
                self._port_transform, z_offset=z_offset
            )
            if pose is not None:
                self.set_pose_target(move_robot=move_robot, pose=pose)
            self.sleep_for(0.05)

        send_feedback("waiting for stabilization")
        self.sleep_for(5.0)
        self.get_logger().info("VLMTrackedInsertion.insert_cable() exiting")
        return True
