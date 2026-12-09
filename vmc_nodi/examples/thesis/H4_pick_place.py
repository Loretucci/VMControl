#!/usr/bin/env python3
"""H4 v0 (pick & place, step 0): TCP to the pre-grasp above the BALL seen by the camera.

Same VMC as H3/H2: 3 point pairs P_i <-> Q_i (position AND orientation of the EEc), joint limit barriers.
Built from H2.py (ArUco marker version, unchanged). [NEW 16/11/2026] marker-specific parts removed
(quat_z_axis, tilt filter, --max-tilt, --fixed-marker), marker -> ball in names and messages.

[NEW 13/11/2026] v0 = communication test only: zivid_ball_node.py -> /h4/ball_pose -> H4 -> robot.
- Target topic default: /h4/ball_pose (PoseStamped, fr3_link0, m, ball centre, identity orientation: ignored).
- Measurements are filtered: a new position is accepted only if two consecutive measurements agree
  (--confirm-tol) and the goal is inside the --workspace box. No new valid ball -> the last goal is kept.
- Goal = ball centre + --approach (0.10 m) along z_B = PRE-GRASP. No descent yet.
- r* is set directly on the goal: speed and force are limited by the virtual mechanism
  (TanhSpring saturation F_max and damper D -> v ~ F_max/D per axis).
- The desired orientation is computed ONCE at start and kept fixed; only the position moves.
- --fixed-ball X Y Z: fixed ball, simulation without ROS.
- Shoulder spring stays OFF unless --base-target / --base-follow-target are given.
- Gripper (scene fr3_robotiq/scene_h4.xml): simple POSITION control of the model fingers through the
  "gripper_position" equality (finger_joint = q, 0 open ... 0.7 closed), same width units as gripper_node.py.
  No force limit yet (the equality has none): fine while the ball has no contacts. VMC on the fingers later.
- [NEW 13/11/2026, step 1] H4 DECIDES the gripper opening (first rule only):
    TCP within --open-tol of the pre-grasp -> opening = --grasp-width (0.086 m = 2r + 2 cm), latched.
  Where the decision goes:
    simulation           : it moves the model fingers directly (no ROS needed)
    --command-gripper    : it is also published on --gripper-cmd-topic (/hand/finger_distance -> gripper_node.py),
                           only when it changes (gripper_node.py drops commands closer than 0.1 s)
    real robot           : (--update-state) the model fingers FOLLOW the real gripper (/gripper/current_distance)
    --manual-gripper     : H4 decides nothing; in simulation the model follows /hand/finger_distance (terminal)

Runs in pure simulation (robot simulated, ball from the camera or fixed) or on the real FR3 via ROS 2."""

# Make the mujoco_vmc library importable without installing it (no pip install / venv on our PCs).
from pathlib import Path
import sys

project_root = str(Path(__file__).resolve().parent.parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import argparse
import threading
import time

import mujoco
import numpy as np

from vmc_common import draw_segment, draw_sphere, run_loop   # same folder: real-time loop + viewer drawing

from mujoco_vmc import (
    LinearDamper,
    MuJoCoSite,
    ObjectState,
    StaticObject,
    TanhSpring,
    VirtualConnection,
    VirtualMechanism,
    add_joint_limit_springs,
    resolve_menagerie_path,
)

FLANGE_Z = 0.107  # position of the flange along the z axis of fr3_link7, in m
N_PAIRS = 3       # number of point pairs: total gains are divided among them


def rotation_angle(R_a, R_b):
    """Angle (rad) of the rotation that brings frame R_a onto frame R_b."""
    cos_angle = (np.trace(R_a.T @ R_b) - 1.0) / 2.0
    return float(np.arccos(np.clip(cos_angle, -1.0, 1.0)))


def rot_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class BallTarget:   # [NEW 16/11/2026] was CameraTarget (H2): marker tilt check removed, renamed
    """Filtered ball measurements, written by the ROS thread and read by the control loop.

    A measurement becomes the new goal only if:
      1. it agrees within confirm_tol with the PREVIOUS measurement (two consecutive captures),
      2. the goal (ball centre + approach) is inside the workspace box.
    """

    def __init__(self, approach, confirm_tol, workspace):
        self.approach = approach
        self.confirm_tol = confirm_tol
        self.ws = np.asarray(workspace, dtype=float).reshape(3, 2)   # [[xmin, xmax], [ymin, ymax], [zmin, zmax]]
        self._lock = threading.Lock()
        self._candidate = None        # previous measurement, waiting for confirmation
        self.goal = None              # last accepted goal (TCP target), base frame [m]
        self.ball = None              # last accepted ball centre [m]
        self.t_goal = None            # perf_counter time of the last accepted goal
        self.n_rejected = 0

    def update(self, p_ball):
        """Called for every new measurement (ROS callback, or twice with --fixed-ball)."""
        p_ball = np.asarray(p_ball, dtype=float)
        with self._lock:
            # 1. confirmation: two consecutive measurements must agree
            confirmed = (self._candidate is not None
                         and np.linalg.norm(p_ball - self._candidate) < self.confirm_tol)
            self._candidate = p_ball
            if not confirmed:
                return
            # 2. workspace check on the goal (above the ball, along the vertical axis)
            goal = p_ball + np.array([0.0, 0.0, self.approach])
            if np.any(goal < self.ws[:, 0]) or np.any(goal > self.ws[:, 1]):
                self.n_rejected += 1
                return
            self.goal = goal
            self.ball = p_ball
            self.t_goal = time.perf_counter()

    def get(self):
        """Return (goal, ball, age_s) of the last accepted goal, or (None, None, None)."""
        with self._lock:
            if self.goal is None:
                return None, None, None
            return self.goal.copy(), self.ball.copy(), time.perf_counter() - self.t_goal


def main():
    parser = argparse.ArgumentParser(description="Franka FR3 - H4 v0: TCP to the pre-grasp above the ball")  # [NEW 13/11/2026]

    # [NEW 14/11/2026] --------------------------------------------------------------------------------
    # SIMULATION ONLY (laptop, no real robot): ignored or useless with --update-state
    # --------------------------------------------------------------------------------------------------
    sim = parser.add_argument_group("SIMULATION ONLY (laptop, no real robot)")
    sim.add_argument("--fixed-ball", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                     help="No camera: fixed ball centre in m")
    sim.add_argument("--gripper-ros", action="store_true",
                     help="Start ROS also with --fixed-ball (needed by --manual-gripper / --command-gripper)")
    sim.add_argument("--gripper-width", type=float, default=0.140,
                     help="Initial opening of the model gripper in m (0.140 = fully open)")
    # --------------------------------------------------------------------------------------------------

    # MuJoCo loop / viewer: used in simulation AND with the real robot  # [NEW 14/11/2026] comment
    parser.add_argument("--timestep", type=float, default=0.001, help="Physics timestep in s (1 kHz)")
    parser.add_argument("--headless", action="store_true", help="Run without the MuJoCo viewer")
    parser.add_argument("--duration", type=float, default=0.0, help="Duration in s (<= 0 runs indefinitely)")
    parser.add_argument("--print-period", type=float, default=0.5, help="Period in s of the status print")
    parser.add_argument("--render-hz", type=float, default=30.0, help="Viewer refresh rate in Hz")

    # Control: TOTAL values, divided among the 3 point pairs (same as H3)
    parser.add_argument("--stiffness", type=float, default=300.0, help="TOTAL spring stiffness in N/m")
    parser.add_argument("--damping", type=float, default=30.0, help="TOTAL damper coefficient in N*s/m")
    parser.add_argument("--max-force", type=float, default=15.0, help="TOTAL spring force saturation in N, per axis")

    # Target from the camera (zivid_ball_node.py)
    parser.add_argument("--target-topic", type=str, default="/h4/ball_pose",   # [NEW 13/11/2026] ball node
                        help="Ball centre topic (geometry_msgs/PoseStamped, fr3_link0, m) from zivid_ball_node.py")
    parser.add_argument("--approach", type=float, default=0.10,
                        help="Pre-grasp: height of the TCP goal above the ball centre, in m (vertical axis)")
    parser.add_argument("--confirm-tol", type=float, default=0.01,
                        help="Two consecutive measurements must agree within this distance (m) to be accepted")
    parser.add_argument("--workspace", type=float, nargs=6, default=[0.25, 0.85, -0.45, 0.45, 0.10, 0.60],
                        metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"),
                        help="Box (base frame, m) the TCP goal must be inside, otherwise it is rejected")
    parser.add_argument("--wait-target", type=float, default=10.0,
                        help="At start, wait at most this many seconds for the first valid ball")
    parser.add_argument("--target-timeout", type=float, default=2.0,
                        help="Status warning if no new valid ball for this many seconds (the last goal is kept)")

    # [NEW 13/11/2026] Gripper (model + real): position control, same width units as gripper_node.py
    parser.add_argument("--gripper-topic", type=str, default=None,
                        help="Float64 opening topic [m]. Default: /hand/finger_distance in simulation, "
                             "/gripper/current_distance with --update-state (model follows the real gripper)")
    parser.add_argument("--gripper-speed", type=float, default=1.0,
                        help="Max speed of the model finger_joint in rad/s (smooths the command)")
    # [NEW 13/11/2026] gripper decided by H4
    parser.add_argument("--manual-gripper", action="store_true",
                        help="H4 does not decide the opening: model follows /hand/finger_distance (simulation)")
    parser.add_argument("--command-gripper", action="store_true",
                        help="Publish H4's opening to --gripper-cmd-topic (real gripper via gripper_node.py)")
    parser.add_argument("--gripper-cmd-topic", type=str, default="/hand/finger_distance",
                        help="Topic of H4's opening command (Float64, m); e.g. /prova/gripper for a dry run")
    parser.add_argument("--grasp-width", type=float, default=0.086,
                        help="Opening commanded at the pre-grasp, in m (ball: 2r + 2 cm)")
    parser.add_argument("--open-tol", type=float, default=0.01,
                        help="Open to --grasp-width when the TCP is closer than this to the pre-grasp (m)")

    # Orientation (same as H3: fixed for the whole run)
    parser.add_argument("--target-yaw", type=float, default=0.0,
                        help="Rotation in deg of the target orientation about the vertical axis (0 = keep the initial one)")
    parser.add_argument("--target-rpy", type=float, nargs=3, default=None, metavar=("ROLL", "PITCH", "YAW"),
                        help="If given: FIXED gripper orientation in deg (see H3), e.g. 0 0 -45")
    parser.add_argument("--max-start-angle", type=float, default=60.0,
                        help="Safety: do not start if the target orientation is farther than this from the initial one (deg)")

    # EEc and tool geometry (same as H3)
    parser.add_argument("--offset", type=float, default=0.244, help="Flange -> TCP distance in m (Desk: 0.244)")
    parser.add_argument("--arm-length", type=float, default=0.15, help="Distance in m of P1, P2 from the TCP")
    parser.add_argument("--p3-length", type=float, default=0.244, help="Distance in m of P3 above the TCP")
    parser.add_argument("--tool-yaw", type=float, default=0.0, help="Gripper rotation in deg about the flange z axis")
    parser.add_argument("--scene", type=str, default=None, help="MuJoCo scene XML (default: menagerie FR3)")

    # Shoulder spring (same as H3)
    parser.add_argument("--base-target", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"))
    parser.add_argument("--base-arm", type=float, default=0.3)
    parser.add_argument("--base-arm-angle", type=float, default=0.0)
    parser.add_argument("--base-stiffness", type=float, default=50.0)
    parser.add_argument("--base-damping", type=float, default=5.0)
    parser.add_argument("--base-max-force", type=float, default=5.0)
    parser.add_argument("--base-follow-target", action="store_true",
                        help="Shoulder spring towards r* (follows the camera target)")

    # Joint limit barriers (same as H3)
    parser.add_argument("--no-joint-limits", action="store_true")
    parser.add_argument("--joint-limit-tolerance", type=float, default=0.25)
    parser.add_argument("--joint-limit-torque", type=float, nargs=2, default=[20.0, 5.0], metavar=("BIG", "SMALL"))
    parser.add_argument("--joint-limit-damping", type=float, default=2.0)

    # ROS 2 (real robot)
    parser.add_argument("--update-state", action="store_true", help="Read the real robot joint state from ROS")
    parser.add_argument("--publish-torques", action="store_true", help="Publish computed joint torques to ROS")
    parser.add_argument("--sub-topic", type=str, default="/robot1/franka/joint_states",  # [05/11] new driver (franka_ros2_humble)
                        help="Topic with the real robot JointState")
    parser.add_argument("--torque-pub-topic", type=str, default="/robot1/torque_subscriber_controller/external_torques",  # [05/11]
                        help="Topic where torques are published (use /prova/coppie for a dry run)")
    parser.add_argument("--torque-mode", type=str, default="vmc", choices=["total", "vmc"])
    parser.add_argument("--pub-rate", type=float, default=0.0,     # [05/11] 0 = publish immediately (Omar's update)
                        help="Torque publishing rate in Hz; 0 (default) = publish right after each control step")
    parser.add_argument("--reliable", action="store_true",          # [05/11] Omar's update: BEST_EFFORT by default
                        help="Use RELIABLE QoS for robot state/torques instead of the default BEST_EFFORT (depth 1)")

    args = parser.parse_args()
    use_base = args.base_target is not None or args.base_follow_target

    # ------------------------------------------------------------------
    # Model: FR3 + 4 sites on fr3_link7 (TCP, P1, P2, P3) - same as H3
    # ------------------------------------------------------------------
    scene_xml = (resolve_menagerie_path() / "franka_fr3" / "scene.xml") if args.scene is None \
        else Path(args.scene).expanduser()
    print(f"Scene: {scene_xml}")
    spec = mujoco.MjSpec.from_file(str(scene_xml))
    link7 = spec.body("fr3_link7")

    tcp_local = np.array([0.0, 0.0, FLANGE_Z + args.offset])
    finger_axis = rot_z(np.deg2rad(args.tool_yaw)) @ np.array([1.0, 0.0, 0.0])
    sites_local = {
        "eec": tcp_local,
        "p1": tcp_local + args.arm_length * finger_axis,
        "p2": tcp_local - args.arm_length * finger_axis,
        "p3": tcp_local - np.array([0.0, 0.0, args.p3_length]),
    }
    colors = {"eec": [0, 1, 0, 1], "p1": [1, 0, 0, 1], "p2": [1, 0, 0, 1], "p3": [0, 0, 1, 1]}
    for name, pos in sites_local.items():
        link7.add_site(name=name, pos=pos.tolist(), size=[0.01, 0, 0], rgba=colors[name])

    if use_base:
        base_dir = np.deg2rad(args.base_arm_angle)
        spec.body("fr3_link1").add_site(name="base_arm",
                                        pos=[args.base_arm * np.cos(base_dir), args.base_arm * np.sin(base_dir), 0.0],
                                        size=[0.015, 0, 0], rgba=[0, 0, 1, 1])

    model = spec.compile()
    model.opt.timestep = args.timestep
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    arm_joints = [f"fr3_joint{i}" for i in range(1, 8)]
    limits = None
    if not args.no_joint_limits:
        big, small = args.joint_limit_torque
        limits = add_joint_limit_springs(model, tolerance=args.joint_limit_tolerance,
                                         max_torque=[big] * 4 + [small] * 3,
                                         damping=args.joint_limit_damping, joint_names=arm_joints)
        print(f"Joint limit barriers ON: tolerance {args.joint_limit_tolerance} rad, max torque {big}/{small} Nm")
    arm_qpos = [model.jnt_qposadr[model.joint(n).id] for n in arm_joints]
    arm_range = np.array([model.jnt_range[model.joint(n).id] for n in arm_joints])

    eec_id = model.site("eec").id

    # [NEW 13/11/2026] Model gripper: width [m] -> finger_joint angle, same linear map as gripper_node.py
    # (rPR = (1 - w / 0.140) * 255, 0 = open ... 255 = closed  <->  q = 0 ... 0.7 rad)
    GRIP_MAX_WIDTH, GRIP_Q_CLOSED = 0.140, 0.7

    def width_to_q(width):
        return GRIP_Q_CLOSED * (1.0 - np.clip(width, 0.0, GRIP_MAX_WIDTH) / GRIP_MAX_WIDTH)

    try:
        grip_eq = model.equality("gripper_position").id
    except KeyError:
        grip_eq = None                     # scene without the Robotiq: nothing to command
    grip_lock = threading.Lock()
    grip_width_cmd = [args.gripper_width]  # opening the MODEL fingers go to (policy, terminal or real gripper)
    policy_width = None                    # [NEW 13/11/2026] H4's decision (None = nothing decided yet)
    published_width = None                 # [NEW 13/11/2026] last value sent to gripper_node.py
    grip_q = width_to_q(args.gripper_width)
    if grip_eq is not None:
        model.eq_data[grip_eq, 0] = grip_q
        print(f"Model gripper: position control, initial opening {args.gripper_width:.3f} m")
    point_ids = [model.site(name).id for name in ("p1", "p2", "p3")]

    # ------------------------------------------------------------------
    # Virtual mechanism: 3 pairs P_i <-> Q_i (same as H3)
    # ------------------------------------------------------------------
    r_star = data.site_xpos[eec_id].copy()   # [NEW H2] placeholder, set to the real TCP before the loop
    k_pair, d_pair, f_pair = args.stiffness / N_PAIRS, args.damping / N_PAIRS, args.max_force / N_PAIRS

    targets, connections = [], []
    for i, sid in enumerate(point_ids, start=1):
        target = StaticObject(ObjectState(np.zeros(3), linear_velocity=np.zeros(3)), name=f"Q{i}")
        targets.append(target)
        connections.append(VirtualConnection(
            source=MuJoCoSite(sid, f"P{i}"), target=target,
            components=[TanhSpring(stiffness=k_pair, max_force=f_pair), LinearDamper(damping=d_pair)],
            name=f"P{i}_to_Q{i}"))

    if use_base:
        base_id = model.site("base_arm").id
        base_point = np.array(args.base_target, dtype=float) if args.base_target is not None else r_star.copy()
        base_target = StaticObject(ObjectState(base_point, linear_velocity=np.zeros(3)), name="box")
        connections.append(VirtualConnection(
            source=MuJoCoSite(base_id, "B"), target=base_target,
            components=[TanhSpring(stiffness=args.base_stiffness, max_force=args.base_max_force),
                        LinearDamper(damping=args.base_damping)],
            name="B_to_box"))
    mechanism = VirtualMechanism(connections=connections)

    # [NEW H2] H3's set_targets() split in two: the orientation is computed ONCE (start pose),
    # the position r* is set to the camera goal at every step
    def desired_orientation():
        """R_desired of the fr3_link7/TCP frame (same rules as H3, evaluated once at start)."""
        if args.target_rpy is None:
            R_now = data.site_xmat[eec_id].reshape(3, 3)
            return rot_z(np.deg2rad(args.target_yaw)) @ R_now
        roll, pitch, yaw = np.deg2rad(args.target_rpy)
        pointing_down = np.diag([1.0, -1.0, -1.0])
        R_gripper = rot_z(yaw) @ rot_y(pitch) @ rot_x(roll) @ pointing_down
        return R_gripper @ rot_z(np.deg2rad(-args.tool_yaw))

    def update_targets(r, R_desired):
        """Q_i = r + R_desired (P_i - TCP): the target triangle with its TCP in r."""
        for target, name in zip(targets, ("p1", "p2", "p3")):
            target.set_state(ObjectState(r + R_desired @ (sites_local[name] - tcp_local), linear_velocity=np.zeros(3)))
        if use_base and args.base_target is None:
            base_target.set_state(ObjectState(r.copy(), linear_velocity=np.zeros(3)))

    # ------------------------------------------------------------------
    # Ball target: ROS subscription (or fixed ball)
    # ------------------------------------------------------------------
    ball_target = BallTarget(args.approach, args.confirm_tol, args.workspace)
    use_camera = args.fixed_ball is None
    use_robot_ros = args.update_state or args.publish_torques
    bridge = None

    use_gripper_ros = grip_eq is not None and (use_camera or use_robot_ros or args.gripper_ros
                                               or args.command_gripper)  # [NEW 13/11/2026]
    if use_camera or use_robot_ros or use_gripper_ros:
        from mujoco_vmc import RobotROSBridge, RobotStateSynchronizer   # imports rclpy: only when ROS is used
        synchronizer = RobotStateSynchronizer(model)
        # The bridge also creates the ROS node used for the camera subscription (it spins in a background thread)
        bridge = RobotROSBridge(
            synchronizer=synchronizer,
            sub_topic=args.sub_topic if args.update_state else None,
            pub_torque_topic=args.torque_pub_topic if args.publish_torques else None,
            pub_rate_hz=args.pub_rate,
            node_name="h4_vmc",   # [NEW 13/11/2026]
            reliable=args.reliable,
        )
        bridge.start()

    if use_camera:
        from geometry_msgs.msg import PoseStamped

        def _ball_cb(msg):
            p = msg.pose.position          # orientation (identity) ignored
            ball_target.update([p.x, p.y, p.z])

        bridge.node.create_subscription(PoseStamped, args.target_topic, _ball_cb, 1)
        print(f"Listening for the ball on {args.target_topic}")   # [NEW 13/11/2026]
    else:
        # fixed ball: give it twice so it is "confirmed"
        for _ in range(2):
            ball_target.update(args.fixed_ball)
        print(f"Fixed ball (no camera): {args.fixed_ball}")

    # [NEW 13/11/2026] Model gripper command (simulation) or real gripper opening (real robot)
    grip_pub = None
    if use_gripper_ros:
        from std_msgs.msg import Float64
        grip_topic = args.gripper_topic or ("/gripper/current_distance" if args.update_state else "/hand/finger_distance")

        # [NEW 13/11/2026] publisher of H4's opening command (to gripper_node.py)
        if args.command_gripper:
            grip_pub = bridge.node.create_publisher(Float64, args.gripper_cmd_topic, 10)
            print(f"Gripper command published on {args.gripper_cmd_topic}")

        def _grip_cb(msg):
            w = msg.data
            if np.isfinite(w) and 0.0 < w <= GRIP_MAX_WIDTH:   # 0.0 = "ignore", as in gripper_node.py
                with grip_lock:
                    grip_width_cmd[0] = w

        # [NEW 13/11/2026] the model listens only to the terminal (manual, simulation) or to the real gripper
        if args.update_state or args.manual_gripper:
            bridge.node.create_subscription(Float64, grip_topic, _grip_cb, 1)
            print(f"Model gripper listening on {grip_topic}")

    def stop(msg):
        print(msg)
        if bridge is not None:
            bridge.stop()

    # SAFETY: wait for the first real robot state (same as H3)
    if args.update_state:
        t0 = time.perf_counter()
        while not bridge.apply_incoming_state(data):
            if time.perf_counter() - t0 > 5.0:
                return stop(f"No robot state received on {args.sub_topic} within 5 s: stopping.")
            time.sleep(0.01)
        print(f"Received robot state. Real TCP position: {np.round(data.site_xpos[eec_id], 4)}")

    # SAFETY: wait for the first valid (confirmed, inside the workspace) ball goal
    t0 = time.perf_counter()
    goal, ball, _ = ball_target.get()
    while goal is None:
        if time.perf_counter() - t0 > args.wait_target:
            return stop(f"No valid ball on {args.target_topic} within {args.wait_target} s "
                        f"(rejected: {ball_target.n_rejected}): stopping.")
        time.sleep(0.05)
        goal, ball, _ = ball_target.get()
    print(f"Ball: {np.round(ball, 4)}  ->  pre-grasp TCP goal (+{args.approach} m): {np.round(goal, 4)}")
    print(f"Distance TCP -> goal: {np.linalg.norm(goal - data.site_xpos[eec_id]):.3f} m, ")

    # r* starts at the goal
    r_star[:] = goal
    R_desired = desired_orientation()
    update_targets(r_star, R_desired)

    angle0 = np.degrees(rotation_angle(data.site_xmat[eec_id].reshape(3, 3), R_desired))
    print(f"Initial orientation error: {angle0:.1f} deg")
    if angle0 > args.max_start_angle:
        return stop(f"Target orientation too far ({angle0:.1f} deg > {args.max_start_angle:.1f} deg): stopping.")

    current_goal = goal.copy()

    def step_iteration():
        """State from ROS -> move r* towards the camera goal -> VMC torques -> publish -> mj_step."""
        nonlocal current_goal, grip_q, policy_width, published_width
        if args.update_state:
            bridge.apply_incoming_state(data)

        # [NEW 13/11/2026] gripper policy (rule 1): open to the grasp width once at the pre-grasp (latched)
        if grip_eq is not None and not args.manual_gripper:
            if policy_width is None and np.linalg.norm(current_goal - data.site_xpos[eec_id]) < args.open_tol:
                policy_width = args.grasp_width
                print(f"[gripper] TCP at the pre-grasp -> opening {1000 * policy_width:.0f} mm")
            if policy_width is not None:
                if not args.update_state:                   # simulation: the decision moves the model
                    with grip_lock:
                        grip_width_cmd[0] = policy_width
                if grip_pub is not None and policy_width != published_width:   # send only when it changes
                    grip_pub.publish(Float64(data=float(policy_width)))
                    published_width = policy_width

        # [NEW 13/11/2026] model gripper: move finger_joint towards the commanded width (rate limited)
        if grip_eq is not None:
            with grip_lock:
                q_des = width_to_q(grip_width_cmd[0])
            dq_max = args.gripper_speed * model.opt.timestep
            grip_q += np.clip(q_des - grip_q, -dq_max, dq_max)
            model.eq_data[grip_eq, 0] = grip_q

        # latest accepted ball goal (kept if no new one)
        g, _, _ = ball_target.get()
        if g is not None:
            current_goal = g

        r_star[:] = current_goal          # the springs are attached directly to the camera goal
        update_targets(r_star, R_desired)

        data.qfrc_applied[:] = 0.0
        mechanism.apply(model, data)
        if limits is not None:
            limits.apply(model, data)

        if args.publish_torques:
            tau = data.qfrc_applied[synchronizer.qvel_indices].copy()
            if args.torque_mode == "total":
                tau += data.qfrc_bias[synchronizer.qvel_indices]
            bridge.publish(data, torques=tau)

        data.qfrc_applied[:] += data.qfrc_bias       # gravity/Coriolis for the simulated robot only
        mujoco.mj_step(model, data)

    def status():
        tcp = data.site_xpos[eec_id]
        _, _, age = ball_target.get()
        rot_err = np.rad2deg(rotation_angle(data.site_xmat[eec_id].reshape(3, 3), R_desired))
        q = data.qpos[arm_qpos]
        margins = np.minimum(q - arm_range[:, 0], arm_range[:, 1] - q)
        j = int(np.argmin(margins))
        age_txt = "fixed" if not use_camera else f"{age:4.1f} s" + (" OLD" if age > args.target_timeout else "")
        return (f"TCP->goal {1000 * np.linalg.norm(current_goal - tcp):6.1f} mm"
                f" | rot {rot_err:5.2f} deg | ball age {age_txt} | rejected {ball_target.n_rejected}"
                f" | limit q{j + 1} {margins[j]:.2f} rad"
                + (f" | grip model {1000 * grip_width_cmd[0]:5.1f} mm"
                   f" cmd {'-' if policy_width is None else f'{1000 * policy_width:.0f}'} mm"
                   if grip_eq is not None else ""))   # [NEW 13/11/2026]

    def draw(scene):
        """Viewer: measured ball (white), goal (blue), targets Q_i and springs (as H3)."""
        _, b, _ = ball_target.get()
        if b is not None:
            draw_sphere(scene, b, 0.02, [1.0, 1.0, 1.0, 0.8])                          # measured ball: white
            draw_segment(scene, b, current_goal, 0.002, [0.6, 0.6, 1.0, 0.8])
        draw_sphere(scene, current_goal, 0.015, [0.0, 0.3, 1.0, 0.8])                  # goal: blue
        for sid in point_ids:
            draw_segment(scene, data.site_xpos[eec_id], data.site_xpos[sid], 0.004, [0.6, 0.6, 0.6, 0.9])
            draw_sphere(scene, data.site_xpos[sid], 0.015, [1.0, 0.0, 0.0, 1.0])
        for target, sid in zip(targets, point_ids):
            qpt = target.state(model, data).position
            draw_sphere(scene, qpt, 0.015, [1.0, 0.5, 0.0, 0.8])
            draw_segment(scene, data.site_xpos[sid], qpt, 0.003, [1.0, 1.0, 0.0, 0.8])
        if use_base:
            draw_sphere(scene, data.site_xpos[base_id], 0.015, [1.0, 0.0, 0.0, 1.0])

    # [NEW 05/11] with the real robot: lockstep, one control step per received state (Omar's update e4a9206)
    def wait_state(timeout):
        q, dq = bridge.wait_for_new_state(timeout=timeout)
        if q is None:
            return False
        synchronizer.set_state(data, q, dq, forward=True)
        return True

    run_loop(model, data, step_iteration, args.duration, headless=args.headless,
             draw=draw, status=status, print_period=args.print_period, render_hz=args.render_hz,
             wait_state=wait_state if args.update_state else None)

    print(f"Final {status()}")
    if bridge is not None:
        bridge.stop()


if __name__ == "__main__":
    main()
