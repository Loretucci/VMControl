"""Shared configuration: Antonio's H5 defaults with a fixed flange-to-PAD length."""

from dataclasses import asdict, dataclass, fields
import json
from math import isfinite
from pathlib import Path


@dataclass(frozen=True)
class Config:
    frame_id: str = "fr3_link0"
    scene: str = ""
    timestep: float = 0.001
    telemetry_hz: float = 50.0
    policy_hz: float = 50.0
    hand_hz: float = 10.0
    state_timeout: float = 0.2
    reference_timeout: float = 0.3
    gripper_timeout: float = 0.5
    camera_timeout: float = 2.0
    close_timeout: float = 5.0
    command_retry: float = 0.3
    confirm_tol: float = 0.01
    min_confidence: float = 0.15
    workspace: tuple = (0.25, 0.85, -0.45, 0.45, 0.02, 0.40)
    ball_radius: float = 0.033
    table_z: float | None = None
    tip_clearance: float = 0.02
    drop: tuple = (0.45, -0.25)
    drop_radius: float = 0.06
    grasp_width: float = 0.10
    release_width: float = 0.11
    close_width: float = 0.001
    close_tol: float = 0.015
    drop_tol: float = 0.015
    reopen_tol: float = 0.03
    close_speed: float = 0.02
    min_object_width: float = 0.03
    force_setting: int = 30
    stiffness: float = 1500.0
    max_force: float = 2.0
    soft_stiffness: float = 150.0
    soft_force: float = 9.0
    damping: float = 40.0
    carry_height: float = 0.12
    floor_speed: float = 0.15
    funnel_rho0: float = 0.006
    funnel_slope: float = 2.5
    funnel_stiffness: float = 1500.0
    funnel_force: float = 20.0
    table_d0: float = 0.012
    table_stiffness: float = 4000.0
    table_force: float = 15.0
    field_damping: float = 20.0
    camera_force: float = 15.0
    camera_sigma: float = 0.10
    camera_pos: tuple | None = None
    # Lengths from the flange along the tool axis, independent of finger aperture.
    offset: float = 0.244
    pad_offset: float = 0.262
    arm_length: float = 0.25
    p3_length: float = 0.7
    tool_yaw: float = 90.0
    target_yaw: float = 0.0
    target_rpy: tuple | None = None
    max_start_angle: float = 60.0
    joint_limit_tolerance: float = 0.25
    joint_limit_torque: tuple = (20.0, 5.0)
    joint_limit_damping: float = 2.0
    robot_topic: str = "/robot1/franka/joint_states"
    torque_topic: str = "/robot1/torque_subscriber_controller/external_torques"
    detections_topic: str = "/vmc/detections"
    selected_topic: str = "/vmc/c_goal"
    reference_topic: str = "/vmc/reference"
    comparison_topic: str = "/vmc/grasp_target"
    kinematics_topic: str = "/vmc/kinematics"
    hand_feedback_topic: str = "/gripper/feedback"
    hand_command_topic: str = "/gripper/command"

    def __post_init__(self):
        positive = ("timestep", "telemetry_hz", "policy_hz", "hand_hz", "state_timeout",
                    "reference_timeout", "gripper_timeout", "camera_timeout", "close_timeout",
                    "command_retry", "confirm_tol", "ball_radius", "drop_radius", "close_tol",
                    "drop_tol", "close_speed", "stiffness", "max_force", "soft_stiffness",
                    "soft_force", "camera_sigma", "funnel_rho0", "funnel_slope", "funnel_force",
                    "table_d0", "table_force", "pad_offset", "reopen_tol",
                    "funnel_stiffness", "table_stiffness", "arm_length", "p3_length", "joint_limit_tolerance")
        for name in positive:
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("damping", "field_damping", "carry_height", "floor_speed", "tip_clearance",
                     "camera_force", "offset", "joint_limit_damping", "max_start_angle"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if len(self.workspace) != 6 or any(not isfinite(x) for x in self.workspace):
            raise ValueError("workspace needs six finite bounds")
        if any(a >= b for a, b in zip(self.workspace[::2], self.workspace[1::2])):
            raise ValueError("workspace lower bounds must be below upper bounds")
        if len(self.drop) != 2 or not all(isfinite(x) for x in self.drop):
            raise ValueError("drop must contain X Y in metres")
        for name in ("grasp_width", "release_width", "close_width"):
            if not 0.001 <= getattr(self, name) <= 0.14:
                raise ValueError(f"{name} must be in 0.001..0.140 m")
        if not self.close_width < self.min_object_width < self.grasp_width <= self.release_width:
            raise ValueError("Expected close_width < min_object_width < grasp_width <= release_width")
        if type(self.force_setting) is not int or not 1 <= self.force_setting <= 255:
            raise ValueError("force_setting must be the integer rFR setting, 1..255")
        if not 0 <= self.min_confidence <= 1 or not self.frame_id:
            raise ValueError("Invalid confidence threshold or base frame")
        if self.table_z is not None and not isfinite(self.table_z):
            raise ValueError("table_z must be finite")
        if not all(isfinite(x) for x in (self.tool_yaw, self.target_yaw)):
            raise ValueError("Target/tool angles must be finite")
        if len(self.joint_limit_torque) != 2 or any(not isfinite(x) or x < 0 for x in self.joint_limit_torque):
            raise ValueError("joint_limit_torque needs two finite, non-negative limits")
        for name in ("camera_pos", "target_rpy"):
            value = getattr(self, name)
            if value is not None and (len(value) != 3 or not all(isfinite(x) for x in value)):
                raise ValueError(f"{name} must have three finite components")


def load_config(path=None):
    if path is None:
        return Config()
    values = json.loads(Path(path).expanduser().read_text())
    unknown = set(values) - {f.name for f in fields(Config)}
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    for name in ("workspace", "drop", "camera_pos", "target_rpy", "joint_limit_torque"):
        if values.get(name) is not None:
            values[name] = tuple(values[name])
    return Config(**values)


def save_config(path, config=None):
    Path(path).write_text(json.dumps(asdict(config or Config()), indent=2) + "\n")
