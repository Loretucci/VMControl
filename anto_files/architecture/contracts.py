"""Transport-independent snapshots shared by the control policies.

All lengths are metres in ``frame_id``. Stamps are ROS/system nanoseconds,
not local receive times: forwarding a snapshot must not make old data fresh.
"""

from dataclasses import dataclass, field
from math import isfinite

Vector = tuple[float, float, float]
ZERO: Vector = (0.0, 0.0, 0.0)
HOME, PICK, DROP, HOLD = 0, 1, 2, 3


def vector(value) -> Vector:
    result = tuple(float(x) for x in value)
    if len(result) != 3 or not all(isfinite(x) for x in result):
        raise ValueError("Expected three finite coordinates in metres")
    return result


def fresh(stamp_ns: int, now_ns: int, timeout: float) -> bool:
    return stamp_ns > 0 and 0 <= now_ns - stamp_ns <= int(timeout * 1e9)


@dataclass(frozen=True)
class Detection:
    center: Vector
    confidence: float
    radius_m: float = 0.033
    detection_id: int = 0


@dataclass(frozen=True)
class Detections:
    stamp_ns: int
    sequence: int
    frame_id: str
    objects: tuple[Detection, ...] = ()
    valid: bool = True
    reason: str = ""
    simulated: bool = False


@dataclass(frozen=True)
class SelectedTarget:
    stamp_ns: int = 0
    sequence: int = 0
    selection_id: int = 0
    frame_id: str = "fr3_link0"
    center: Vector = ZERO
    confidence: float = 0.0
    radius_m: float = 0.033
    valid: bool = False
    reason: str = "No confirmed detection"
    simulated: bool = False


@dataclass(frozen=True)
class HandFeedback:
    stamp_ns: int = 0
    frame_id: str = "fr3_link0"
    available: bool = False
    holding: bool = False
    stopped: bool = False
    width_m: float = 0.14
    activation: int = 0
    object_status: int = 0
    fault: int = 0
    current_raw: int = 0
    position_echo: int = 0
    requested_position: int = 0
    requested_width_m: float = 0.14
    command_id: int = 0
    echo_ok: bool = False
    reason: str = "No gripper feedback"
    simulated: bool = False

    def usable(self, now_ns: int, timeout: float, *, require_echo: bool = True) -> bool:
        return (self.available and (self.echo_ok or not require_echo) and not self.stopped and self.activation == 3
                and self.fault == 0 and isfinite(self.width_m)
                and 0 <= self.width_m <= 0.14
                and isfinite(self.requested_width_m) and 0.001 <= self.requested_width_m <= 0.14
                and fresh(self.stamp_ns, now_ns, timeout))


@dataclass(frozen=True)
class Reference:
    stamp_ns: int
    sequence: int
    reference_id: int
    frame_id: str
    kind: int = HOLD
    valid: bool = False
    position: Vector = ZERO
    comparison: Vector = ZERO
    table_z: float = 0.0156
    carry_z: float = 0.1356
    allow_close: bool = False
    allow_release: bool = False
    hand: HandFeedback = field(default_factory=HandFeedback)
    reason: str = "Waiting for inputs"
    simulated: bool = False

    def __post_init__(self):
        vector(self.position)
        vector(self.comparison)
        if self.kind not in (HOME, PICK, DROP, HOLD):
            raise ValueError("Unknown reference kind")
        if not isfinite(self.table_z) or not isfinite(self.carry_z) or self.carry_z < self.table_z:
            raise ValueError("Reference heights must be finite, with carry_z >= table_z")


@dataclass(frozen=True)
class Kinematics:
    stamp_ns: int
    frame_id: str
    reference_id: int
    robot_valid: bool
    reference_valid: bool
    tcp: Vector
    # Wire name retained; the control point is now the fixed virtual PAD.
    fingertips: Vector
    target: Vector
    tcp_speed: float
    source_points: tuple[Vector, ...] = ()
    target_points: tuple[Vector, ...] = ()
    reason: str = ""
    simulated: bool = False

    def __post_init__(self):
        for p in (self.tcp, self.fingertips, self.target, *self.source_points, *self.target_points):
            vector(p)
        if not isfinite(self.tcp_speed) or self.tcp_speed < 0:
            raise ValueError("TCP speed must be finite and non-negative")


@dataclass(frozen=True)
class HandCommand:
    stamp_ns: int
    command_id: int
    reference_id: int
    width_m: float
    force_setting: int = 30
    stop: bool = False
    reason: str = ""
    simulated: bool = False

    def __post_init__(self):
        if not isfinite(self.width_m) or not 0.001 <= self.width_m <= 0.14:
            raise ValueError("Gripper width must be between 0.001 and 0.140 m")
        if type(self.force_setting) is not int or not 1 <= self.force_setting <= 255:
            raise ValueError("force_setting is the rFR register, integer 1..255")
