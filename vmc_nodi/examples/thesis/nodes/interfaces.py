#!/usr/bin/env python3
"""[NEW 24/11/2026] Messages of the node architecture (card 20), as plain Python dataclasses.

Step 1 of the migration: the orchestrators (pgoal, pwhere, pgripper) and the mechanism are isolated inside H5 and
exchange ONLY these objects (single process, no ROS). In step 2 the same fields become the ROS 2 messages of the
package ros2_pkgs/vmc_msgs/; the classes here keep the same names and fields, so the conversion is 1:1.

  Ball          one detected ball                            -> vmc_msgs/Ball
  BallArray     everything the camera saw in one capture     -> vmc_msgs/BallArray       /perception/balls
  GripperState  the ONLY interpretation of the gripper       -> vmc_msgs/GripperState    /gripper/state
  Target        where the TCP must go and why               -> vmc_msgs/Target          /target
  TcpState      TCP pose + velocity measured by the vmc      -> nav_msgs/Odometry        /vmc/tcp
  (/vmc/home: start pose of the TCP = HOME and fixed orientation, geometry_msgs/PoseStamped, latched; step 6)
  (/goal_object carries a Ball; /hand/finger_distance is a plain float in m, std_msgs/Float64)

Rules (card 20):
  - all poses in fr3_link0, metres; quaternions in ROS order (x, y, z, w);
  - header.stamp = time of the MEASUREMENT (for Ball / BallArray: the camera capture), in seconds, on one clock
    shared by producer and consumers: data.time in the laptop simulation (/clock, use_sim_time), the ROS clock
    (system time) on the robot (decision 20);
  - messages are IMMUTABLE (frozen dataclasses, read-only arrays, every array copied on construction): a node can
    never change, or keep a reference into, the data of another node. This is what a topic guarantees, and it
    avoids bugs like the np.asarray view of data.xpos found in H5 on 23/11.

Pure Python + numpy: importable from every venv (vmc, yolo) and without ROS. rclpy is imported only by qos().
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Tuple

import numpy as np

FRAME = "fr3_link0"


# ----------------------------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------------------------
def _frozen_array(value, shape) -> np.ndarray:
    """Copy of value as a read-only float array of the given shape."""
    arr = np.array(value, dtype=float).reshape(shape)   # np.array: always a COPY (never a view of the caller's data)
    arr.flags.writeable = False
    return arr


def _set(obj, name, value):
    """Assignment inside __post_init__ of a frozen dataclass."""
    object.__setattr__(obj, name, value)


def quat_from_matrix(R) -> np.ndarray:
    """Rotation matrix -> unit quaternion (x, y, z, w), ROS order, with w >= 0."""
    R = np.asarray(R, dtype=float).reshape(3, 3)
    tr = np.trace(R)
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
        q = [0.0, 0.0, 0.0, (R[k, j] - R[j, k]) / s]
        q[i] = 0.25 * s
        q[j] = (R[j, i] + R[i, j]) / s
        q[k] = (R[k, i] + R[i, k]) / s
    q = np.array(q)
    q /= np.linalg.norm(q)
    return -q if q[3] < 0.0 else q


def matrix_from_quat(q) -> np.ndarray:
    """Quaternion (x, y, z, w), ROS order -> rotation matrix."""
    x, y, z, w = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def quat_angle(q_a, q_b) -> float:
    """Angle (rad) of the rotation between two orientations given as quaternions."""
    d = abs(float(np.dot(np.asarray(q_a, float) / np.linalg.norm(q_a), np.asarray(q_b, float) / np.linalg.norm(q_b))))
    return 2.0 * float(np.arccos(np.clip(d, -1.0, 1.0)))


# ----------------------------------------------------------------------------------------------------------------
# Standard parts (std_msgs/Header, geometry_msgs/Pose)
# ----------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Header:
    stamp: float = 0.0          # s, time of the MEASUREMENT (see the module docstring for the clock)
    frame_id: str = FRAME


@dataclass(frozen=True, eq=False)
class Pose:
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))                   # m
    orientation: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0, 1.0]))  # (x, y, z, w)

    def __post_init__(self):
        _set(self, "position", _frozen_array(self.position, 3))
        q = np.array(self.orientation, dtype=float).reshape(4)
        _set(self, "orientation", _frozen_array(q / np.linalg.norm(q), 4))

    @classmethod
    def from_matrix(cls, position, R) -> "Pose":
        return cls(position, quat_from_matrix(R))

    @property
    def rotation(self) -> np.ndarray:
        """Rotation matrix of the orientation (a new array: free to modify)."""
        return matrix_from_quat(self.orientation)

    def distance(self, other: "Pose") -> Tuple[float, float]:
        """(position distance [m], orientation angle [rad]) between two poses."""
        return (float(np.linalg.norm(self.position - other.position)),
                quat_angle(self.orientation, other.orientation))


# ----------------------------------------------------------------------------------------------------------------
# Custom messages (future package vmc_msgs)
# ----------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class Ball:
    """One ball (camera -> pgoal inside a BallArray; pgoal -> pwhere on /goal_object).
    valid = False means "no ball" (used on /goal_object when pgoal has nothing to choose)."""
    header: Header = field(default_factory=Header)   # stamp = CAPTURE time, frame_id = fr3_link0
    valid: bool = True
    center: np.ndarray = field(default_factory=lambda: np.zeros(3))   # m, fr3_link0
    radius: float = 0.033                                             # m
    confidence: float = 1.0                                           # detector confidence [0, 1]
    fit_rms: float = 0.0                                              # m, RMS of the sphere fit
    # future (chat 4): grasp pose (position + orientation) for non-symmetric objects

    def __post_init__(self):
        _set(self, "center", _frozen_array(self.center, 3))

    @classmethod
    def none(cls, stamp: float = 0.0) -> "Ball":
        """The "no ball" message."""
        return cls(header=Header(stamp), valid=False)

    def moved(self, other: "Ball", tol: float) -> bool:
        """True if the two messages describe a different ball: validity changed or centre moved more than tol."""
        if self.valid != other.valid:
            return True
        return self.valid and float(np.linalg.norm(self.center - other.center)) > tol


@dataclass(frozen=True, eq=False)
class BallArray:
    """Everything the camera saw in ONE capture. Empty = "I see nothing" (an event, not a silence):
    the camera publishes it at every capture."""
    header: Header = field(default_factory=Header)   # stamp = CAPTURE time
    balls: Tuple[Ball, ...] = ()

    def __post_init__(self):
        _set(self, "balls", tuple(self.balls))       # tuple: the list cannot be changed after publishing


@dataclass(frozen=True, eq=False)
class GripperState:
    """State of the hand. The ONLY interpretation of the Robotiq registers is done in the gripper driver
    (gOBJ validated with the rPR echo + gGTO + width range); pwhere reads `state`, the vmc reads only `width`."""
    MOVING = 0          # fingers moving, or status not valid yet for the last command
    OPEN = 1            # stopped at the commanded opening (opening command)
    HOLDING = 2         # stopped on an object while closing, width inside [object_width_min, object_width_max]
    CLOSED_EMPTY = 3    # closed on nothing (missed grasp / object lost)
    FAULT = 255         # driver fault, watchdog or stop

    header: Header = field(default_factory=Header)   # stamp = time of the Modbus read
    state: int = MOVING
    width: float = 0.140        # m, measured opening
    width_cmd: float = 0.140    # m, last command APPLIED by the gripper (rPR echo); 0.001 = close
    current: int = 0            # gCU (raw)

    CLOSE_CMD_MAX = 0.005   # [NEW 24/11/2026] m: width_cmd at or below this = the last command is "close"
                            # (gripper_node.py: 0.001 -> rPR 255 -> echo width_cmd 0.0; simulation: 0.001)

    @property
    def holding(self) -> bool:
        return self.state == self.HOLDING

    @property
    def closing(self) -> bool:
        """[NEW 24/11/2026] The last command APPLIED by the gripper is "close" (from width_cmd, the rPR echo).
        The only place where "the hand is closing" is read from the gripper state (pwhere, vmc mechanism)."""
        return self.width_cmd <= self.CLOSE_CMD_MAX


@dataclass(frozen=True, eq=False)
class Target:
    """Where the TCP must go, and why. [NEW 24/11/2026] TCP = fingertips with the gripper CLOSED on the object
    (H5 --offset 0.262, since 23/11): field renamed tips -> tcp. The pose is already resolved by pwhere (orientation
    included); `kind` travels TOGETHER with the pose, so pgripper and the vmc never see one without the other."""
    BALL = 1            # grasp the ball
    DROP = 2            # carry the object to the drop point and release it
    HOME = 3            # nothing to do: go home

    header: Header = field(default_factory=Header)   # stamp = time pwhere computed it
    kind: int = HOME
    tcp: Pose = field(default_factory=Pose)

    def changed(self, other: "Target", pos_tol: float = 1e-4, ang_tol: float = 1e-3) -> bool:
        """True if kind changed or the pose moved more than pos_tol [m] / ang_tol [rad] (publish only then)."""
        if other is None or self.kind != other.kind:
            return True
        d_pos, d_ang = self.tcp.distance(other.tcp)
        return d_pos > pos_tol or d_ang > ang_tol


# [NEW 24/11/2026] PROVISIONAL format of /gripper/state until vmc_msgs exists (card 20):
# std_msgs/Float32MultiArray, data = [state, width, width_cmd, current] in THIS order. It is built only by
# make_state_msg() in gripper_node.py and decoded only by the function below (one point to change in step 2).
# No header in Float32MultiArray: the reader passes the arrival time as stamp.
GRIPPER_STATE_LAYOUT = ("state", "width", "width_cmd", "current")


def gripper_state_from_array(data, stamp: float) -> GripperState:
    """Decode the provisional /gripper/state (Float32MultiArray.data) into a GripperState.
    Raises ValueError on a wrong length or an unknown state code (caller: log it and keep the last state)."""
    values = [float(v) for v in data]
    if len(values) != len(GRIPPER_STATE_LAYOUT):
        raise ValueError(f"/gripper/state: expected {len(GRIPPER_STATE_LAYOUT)} values "
                         f"{GRIPPER_STATE_LAYOUT}, got {len(values)}")
    state = int(round(values[0]))
    if state not in (GripperState.MOVING, GripperState.OPEN, GripperState.HOLDING,
                     GripperState.CLOSED_EMPTY, GripperState.FAULT):
        raise ValueError(f"/gripper/state: unknown state code {values[0]}")
    return GripperState(Header(stamp), state=state, width=values[1], width_cmd=values[2],
                        current=int(round(values[3])))


# [NEW 24/11/2026] PROVISIONAL format of /perception/balls until vmc_msgs exists (card 20):
# geometry_msgs/PoseArray, one Pose per ball (centre in fr3_link0, identity orientation), EMPTY list = "I see
# nothing". Built by camera_node.py (camera_offset patch already applied), decoded only by the function below.
# Radius, confidence and fit RMS are not in PoseArray: defaults of Ball.
def ball_array_from_points(points, stamp: float) -> BallArray:
    """Decode the provisional /perception/balls: points = [(x, y, z), ...] (the Pose.position of each pose).
    stamp: the reader passes its own clock (arrival time) until header and reader share one clock."""
    hdr = Header(stamp)
    return BallArray(hdr, tuple(Ball(hdr, center=p) for p in points))


KIND_NAMES = {Target.BALL: "ball", Target.DROP: "drop", Target.HOME: "home"}
STATE_NAMES = {GripperState.MOVING: "moving", GripperState.OPEN: "open", GripperState.HOLDING: "holding",
               GripperState.CLOSED_EMPTY: "closed_empty", GripperState.FAULT: "fault"}


@dataclass(frozen=True, eq=False)
class TcpState:
    """TCP measured by the vmc (-> nav_msgs/Odometry on /vmc/tcp, 1 every 10 states = 100 Hz).
    Used by pgripper: TCP-target error (with hysteresis) and "still" (speed)."""
    header: Header = field(default_factory=Header)   # stamp = time of the joint state it comes from
    pose: Pose = field(default_factory=Pose)
    linear_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))    # m/s, fr3_link0
    angular_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))   # rad/s, fr3_link0

    def __post_init__(self):
        _set(self, "linear_velocity", _frozen_array(self.linear_velocity, 3))
        _set(self, "angular_velocity", _frozen_array(self.angular_velocity, 3))

    @property
    def speed(self) -> float:
        return float(np.linalg.norm(self.linear_velocity))


# ----------------------------------------------------------------------------------------------------------------
# Topics and QoS (card 20). Used from step 5; in step 1 they only document who talks to whom.
# ----------------------------------------------------------------------------------------------------------------
# QoS families: STATE = states and commands (R, TL, depth 1: a late subscriber gets the last value; the subscriber
# must ask TL too); FAST = fast streams (BE, V, 1); SLOW = slow streams (R, V, 1); EVENT = events (R, V, 10).
STATE, FAST, SLOW, EVENT = "state", "fast", "slow", "event"

TOPICS = {
    "balls":          ("/perception/balls",     SLOW),    # camera   -> pgoal                BallArray
    "goal_object":    ("/goal_object",          STATE),   # pgoal    -> pwhere               Ball
    "gripper_state":  ("/gripper/state",        SLOW),    # gripper  -> pwhere, vmc, diag    GripperState
    "target":         ("/target",               STATE),   # pwhere   -> pgripper, vmc        Target
    "tcp":            ("/vmc/tcp",              FAST),    # vmc      -> pgripper             Odometry
    "home":           ("/vmc/home",             STATE),   # vmc      -> pwhere               PoseStamped (decision 22)
    "clock":          ("/clock",                FAST),    # vmc      -> orchestrators        Clock (SIMULATION only)
    "finger_distance": ("/hand/finger_distance", STATE),  # pgripper -> gripper              Float64 [m]
    "diagnostics":    ("/diagnostics",          EVENT),   # diagnosis -> log / rosbag        DiagnosticArray
}


# ----------------------------------------------------------------------------------------------------------------
# [NEW 26/11/2026] Shared parameters: ONE source for the values that several nodes must agree on. Every argparse
# takes its default from here, and the launch passes them from here to all the processes at once.
#   drop               drop point x, y on the table (m)          vmc (goal, viewer), pgoal (delivered), pwhere (DROP)
#   table_z            table plane in fr3_link0 (m), touch test  vmc (fields), pwhere (grasp / drop height)
#   tip_clearance      TCP above the table at grasp/release (m)  vmc (fields), pwhere
#   grasp_width        opening with the hand empty (m)           vmc (Mechanism: hand_not_open), pgripper (command)
#   object_width_min/max  HOLDING only for a closed opening in between (m): gripper_node.py (ROS parameters with
#                      the same names, set by the launch), vmc (FakeGripper in simulation / legacy)
# ----------------------------------------------------------------------------------------------------------------
DEFAULTS = {
    "drop": (0.57, -0.23),
    "table_z": 0.0156,
    "tip_clearance": 0.02,
    "grasp_width": 0.10,
    "object_width_min": 0.035,
    "object_width_max": 0.085,
}


# ----------------------------------------------------------------------------------------------------------------
# [NEW 24/11/2026] Conversions dataclass <-> ROS messages (step 5). ONE function per direction and type: the only
# places where a ROS message is built or read. ROS modules are imported inside the functions (this file stays
# importable without ROS). Stamps: float seconds carried in header.stamp as-is. ONE clock for all the nodes (decision
# 20): data.time in the laptop simulation (/clock from the vmc, use_sim_time:=true), the ROS system clock on the robot.
# ----------------------------------------------------------------------------------------------------------------
def _time_to_msg(t: float):
    from builtin_interfaces.msg import Time
    t = max(0.0, float(t))
    sec = int(t)
    return Time(sec=sec, nanosec=min(int((t - sec) * 1e9), 999_999_999))


def _time_from_msg(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def _header_to_msg(h: Header):
    from std_msgs.msg import Header as HeaderMsg
    return HeaderMsg(stamp=_time_to_msg(h.stamp), frame_id=h.frame_id)


def _header_from_msg(m) -> Header:
    return Header(_time_from_msg(m.stamp), m.frame_id)


def _pose_to_msg(p: Pose):
    from geometry_msgs.msg import Point, Quaternion
    from geometry_msgs.msg import Pose as PoseMsg
    x, y, z = (float(v) for v in p.position)
    qx, qy, qz, qw = (float(v) for v in p.orientation)
    return PoseMsg(position=Point(x=x, y=y, z=z), orientation=Quaternion(x=qx, y=qy, z=qz, w=qw))


def _pose_from_msg(m) -> Pose:
    return Pose([m.position.x, m.position.y, m.position.z],
                [m.orientation.x, m.orientation.y, m.orientation.z, m.orientation.w])


def target_to_msg(t: Target):
    """Target -> vmc_msgs/Target (/target)."""
    from vmc_msgs.msg import Target as TargetMsg
    return TargetMsg(header=_header_to_msg(t.header), kind=int(t.kind), tcp=_pose_to_msg(t.tcp))


def target_from_msg(m) -> Target:
    """vmc_msgs/Target -> Target."""
    return Target(_header_from_msg(m.header), int(m.kind), _pose_from_msg(m.tcp))


def tcp_state_to_odometry(s: TcpState):
    """TcpState -> nav_msgs/Odometry (/vmc/tcp). Odometry only as a container: child_frame_id = fr3_link0, so the
    twist is expressed in fr3_link0 like the pose (nav_msgs convention: twist in child_frame_id)."""
    from geometry_msgs.msg import Vector3
    from nav_msgs.msg import Odometry
    m = Odometry()
    m.header = _header_to_msg(s.header)
    m.child_frame_id = s.header.frame_id
    m.pose.pose = _pose_to_msg(s.pose)
    vx, vy, vz = (float(v) for v in s.linear_velocity)
    wx, wy, wz = (float(v) for v in s.angular_velocity)
    m.twist.twist.linear = Vector3(x=vx, y=vy, z=vz)
    m.twist.twist.angular = Vector3(x=wx, y=wy, z=wz)
    return m


def tcp_state_from_odometry(m) -> TcpState:
    """nav_msgs/Odometry (/vmc/tcp) -> TcpState."""
    lin, ang = m.twist.twist.linear, m.twist.twist.angular
    return TcpState(_header_from_msg(m.header), _pose_from_msg(m.pose.pose),
                    linear_velocity=[lin.x, lin.y, lin.z], angular_velocity=[ang.x, ang.y, ang.z])


# [NEW 25/11/2026] step 6 ------------------------------------------------------------------------------------------
def ros_now(node) -> float:
    """Seconds of the node's ROS clock: SIMULATED time (/clock = data.time of the vmc) with use_sim_time:=true,
    system time otherwise. The clock of every stamp an orchestrator writes (decision 17 compares them)."""
    return node.get_clock().now().nanoseconds * 1e-9


def pose_stamped_to_msg(header: Header, pose: Pose):
    """Header + Pose -> geometry_msgs/PoseStamped (/vmc/home)."""
    from geometry_msgs.msg import PoseStamped
    return PoseStamped(header=_header_to_msg(header), pose=_pose_to_msg(pose))


def pose_stamped_from_msg(m):
    """geometry_msgs/PoseStamped -> (Header, Pose)."""
    return _header_from_msg(m.header), _pose_from_msg(m.pose)


def ball_to_msg(b: Ball):
    """Ball -> vmc_msgs/Ball (/goal_object)."""
    from geometry_msgs.msg import Point
    from vmc_msgs.msg import Ball as BallMsg
    x, y, z = (float(v) for v in b.center)
    return BallMsg(header=_header_to_msg(b.header), valid=bool(b.valid), center=Point(x=x, y=y, z=z),
                   radius=float(b.radius), confidence=float(b.confidence), fit_rms=float(b.fit_rms))


def ball_from_msg(m) -> Ball:
    """vmc_msgs/Ball -> Ball."""
    return Ball(_header_from_msg(m.header), bool(m.valid), [m.center.x, m.center.y, m.center.z],
                float(m.radius), float(m.confidence), float(m.fit_rms))


def ball_array_to_pose_array(ba: BallArray):
    """BallArray -> provisional /perception/balls (geometry_msgs/PoseArray), for the producers inside the vmc
    (fake camera in simulation, --fixed-ball, --legacy-topics). nodes/camera_node.py builds its own."""
    from geometry_msgs.msg import PoseArray
    return PoseArray(header=_header_to_msg(ba.header),
                     poses=[_pose_to_msg(Pose(b.center)) for b in ba.balls])


def ball_array_from_pose_array(m) -> BallArray:
    """Provisional /perception/balls (PoseArray) -> BallArray, stamp = header.stamp (CAPTURE time: camera and
    orchestrators on the same clock, decision 17)."""
    return ball_array_from_points([(p.position.x, p.position.y, p.position.z) for p in m.poses],
                                  _time_from_msg(m.header.stamp))


def gripper_state_to_array(gs: GripperState) -> list:
    """GripperState -> provisional /gripper/state data (same order as make_state_msg() of gripper_node.py), for the
    producers inside the vmc (simulated gripper, --legacy-topics)."""
    return [float(gs.state), float(gs.width), float(gs.width_cmd), float(gs.current)]


def qos(family: str):
    """rclpy QoSProfile of a family (imports rclpy only here)."""
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    reliable, transient, depth = {
        STATE: (True, True, 1), FAST: (False, False, 1), SLOW: (True, False, 1), EVENT: (True, False, 10),
    }[family]
    return QoSProfile(
        history=HistoryPolicy.KEEP_LAST, depth=depth,
        reliability=ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.TRANSIENT_LOCAL if transient else DurabilityPolicy.VOLATILE)


# ----------------------------------------------------------------------------------------------------------------
# Self-test: python3 nodes/interfaces.py  (no ROS needed)
# ----------------------------------------------------------------------------------------------------------------
if __name__ == "__main__":
    # 1. copies, not views (the 23/11 bug): changing the source must not change the message
    src = np.array([0.6, 0.0, 0.05])
    b = Ball(Header(1.0), center=src)
    src[0] = 99.0
    assert b.center[0] == 0.6, "Ball.center must be a copy"
    # 2. read-only
    try:
        b.center[0] = 1.0
        raise AssertionError("Ball.center must be read-only")
    except ValueError:
        pass
    # 3. quaternions: round trip on a "pointing down" orientation rotated by 90 deg about z (as H5 with tool-yaw 90)
    Rz = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    R = Rz @ np.diag([1.0, -1.0, -1.0])
    assert np.allclose(Pose.from_matrix([0, 0, 0], R).rotation, R), "quaternion round trip"
    rng = np.random.default_rng(0)
    for _ in range(200):
        q = rng.normal(size=4)
        Rq = matrix_from_quat(q)
        assert np.allclose(matrix_from_quat(quat_from_matrix(Rq)), Rq)
    # 4. Target.changed / Ball.moved
    t1 = Target(Header(0.0), Target.BALL, Pose.from_matrix([0.6, 0.0, 0.036], R))
    assert not t1.changed(replace(t1, header=Header(5.0))), "same target, new stamp: not changed"
    assert t1.changed(replace(t1, kind=Target.DROP)), "kind changed"
    assert t1.changed(replace(t1, tcp=Pose.from_matrix([0.6, 0.001, 0.036], R))), "pose moved 1 mm"
    assert Ball.none().moved(b, 0.01) and not b.moved(replace(b, center=[0.605, 0, 0.05]), 0.01)
    # 5. empty BallArray is a valid message
    assert len(BallArray(Header(2.0)).balls) == 0
    # 6. provisional /gripper/state (float32 values as they arrive from Float32MultiArray)
    gs = gripper_state_from_array(np.array([2, 0.0578, 0.001, 45], dtype=np.float32), stamp=3.0)
    gs_rt = gripper_state_from_array(np.array(gripper_state_to_array(gs), dtype=np.float32), stamp=3.0)
    assert gs_rt.state == gs.state and abs(gs_rt.width - gs.width) < 1e-6 and gs_rt.current == gs.current
    assert gs.holding and abs(gs.width - 0.0578) < 1e-6 and gs.current == 45
    assert gripper_state_from_array([255.0, 0.1, 0.1, 0], 0.0).state == GripperState.FAULT
    for bad in ([1, 0.1, 0.1], [7, 0.1, 0.1, 0]):
        try:
            gripper_state_from_array(bad, 0.0)
            raise AssertionError("bad /gripper/state accepted")
        except ValueError:
            pass
    # 7. closing from width_cmd, provisional /perception/balls
    assert GripperState(width_cmd=0.0).closing and GripperState(width_cmd=0.001).closing
    assert not GripperState(width_cmd=0.10).closing
    ba = ball_array_from_points([(0.6, 0.0, 0.05), (0.5, 0.1, 0.05)], stamp=4.0)
    assert len(ba.balls) == 2 and ba.balls[1].header.stamp == 4.0 and ba.balls[1].valid
    assert len(ball_array_from_points([], 5.0).balls) == 0
    # 8. round trip through the ROS messages (only if ROS + vmc_msgs are sourced)
    import importlib.util
    if importlib.util.find_spec("vmc_msgs") is None or importlib.util.find_spec("nav_msgs") is None:
        print("interfaces.py: ROS / vmc_msgs not sourced: conversion checks SKIPPED")
    else:
        t2 = target_from_msg(target_to_msg(replace(t1, header=Header(12.345678))))
        assert t2.kind == t1.kind and not t2.changed(t1, 1e-9, 1e-9) and abs(t2.header.stamp - 12.345678) < 1e-6
        s1 = TcpState(Header(7.5), Pose.from_matrix([0.5, -0.1, 0.2], R), [0.01, 0.02, -0.03], [0.1, 0.0, 0.2])
        s2 = tcp_state_from_odometry(tcp_state_to_odometry(s1))
        assert np.allclose(s2.pose.position, s1.pose.position) and np.allclose(s2.linear_velocity, s1.linear_velocity)
        assert np.allclose(s2.angular_velocity, s1.angular_velocity) and s2.pose.distance(s1.pose)[1] < 1e-9
        b1 = Ball(Header(3.25), center=[0.6, 0.05, 0.048], radius=0.033, confidence=0.9, fit_rms=0.001)
        b2 = ball_from_msg(ball_to_msg(b1))
        assert not b2.moved(b1, 1e-9) and abs(b2.header.stamp - 3.25) < 1e-6 and abs(b2.confidence - 0.9) < 1e-6
        assert not ball_from_msg(ball_to_msg(Ball.none(1.0))).valid
        ba2 = ball_array_from_pose_array(ball_array_to_pose_array(BallArray(Header(4.5), (b1, b1))))
        assert len(ba2.balls) == 2 and abs(ba2.header.stamp - 4.5) < 1e-6 and not ba2.balls[0].moved(b1, 1e-9)
        h, p = pose_stamped_from_msg(pose_stamped_to_msg(Header(2.0), t1.tcp))
        assert abs(h.stamp - 2.0) < 1e-9 and p.distance(t1.tcp)[0] < 1e-12
        print("interfaces.py: ROS conversions checked (Target, Odometry, Ball, PoseArray, PoseStamped)")
    print("interfaces.py: all checks passed")
