#!/usr/bin/env python3
"""H3: VMC that controls position AND orientation of the custom end-effector (EEc).

Three points rigidly attached to the tool (P1, P2 along the finger axis, P3 on the tool axis,
--p3-length above the TCP) are connected by spring-damper pairs to three fixed target points (Q1, Q2, Q3).
The fixed triangle Q is a copy of the tool triangle P in the desired pose, with its TCP in r*.
Three non-aligned points block all 6 DOF: all springs are at rest only when the two
triangles coincide. No rotational springs are used.
[NEW 02/11/2026] Desired orientation: the initial one rotated by --target-yaw (default) or chosen freely (--target-rpy).
Redundancy (7th DOF): optional VMC spring on the shoulder (--base-target / --base-follow-target, --base-arm-angle).
Joint limit barriers (ReLU springs in joint space) are on by default.
Runs in pure simulation or on the real FR3 via ROS 2 (same structure as H1)."""

# Make the mujoco_vmc library importable without installing it (no pip install / venv on our PCs).
from pathlib import Path
import sys

# This file is in <repo>/examples/thesis/H3.py: three .parent go up to the repo root,
# the folder that contains mujoco_vmc/ (.parent -> thesis, .parent.parent -> examples, .parent.parent.parent -> repo root)
project_root = str(Path(__file__).resolve().parent.parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)  # Python searches for modules in sys.path, starting from index 0

import argparse
import time

import mujoco
import numpy as np

# [NEW 29/10/2026] common real-time loop + viewer drawing (vmc_common.py, same folder)
from vmc_common import draw_segment, draw_sphere, run_loop   # same folder: real-time loop + viewer drawing

from mujoco_vmc import (
    LinearDamper,
    MuJoCoSite,
    ObjectState,
    RobotROSBridge,
    RobotStateSynchronizer,
    StaticObject,
    TanhSpring,
    VirtualConnection,
    VirtualMechanism,
    add_joint_limit_springs,   # [NEW 02/11/2026] joint limit barriers (ReLU springs in joint space)
    resolve_menagerie_path,
)

from vmc_common import GripperFollower, draw_segment, draw_sphere, run_loop

FLANGE_Z = 0.107  # position of the flange (attachment_site) along the z axis of fr3_link7, in m
N_PAIRS = 3       # number of point pairs: total gains are divided among them. Becasue the 3 springs work in parallel togheter

# [NEW 02/11/2026] TODO (also in the project handoff note, 02/11):

    # - Gripper offset: add the real adapter flange -> gripper (MOUNT_OFFSET in fr3_robotiq/build_fr3_robotiq.py,
    #   model TCP 0.2007 m vs Desk 0.244 m) and check --offset again.

    # - Shoulder reference --base-target = centre of the pick box,

    # - Shoulder spring at -90 deg costs TCP accuracy (7-116 mm in simulation): variable gain (strong far from r*,
    #   weak close to it) and choice of the +/-90 side depending on where the boxes are (q1 far from its limits).

    # - Gripper in simulation: option --gripper (open / closed / value 0-0.7) that sets
    #   model.eq_data[model.equality("gripper_position").id][0] (0 = open 136 mm, 0.7 = closed 7 mm);
    #   works with mjDSBL_ACTUATION. For a realistic grasp (limited force like the 2F-140) replace the equality
    #   with a saturated position actuator.

    # - Real gripper: ask Omar how the Robotiq 2F-140 is connected in the lab (driver, ROS topic/service);
    #   the same command must also update eq_data so that the viewer stays aligned.

#Relative rotations in order to print the result: orientation error between R_TCP and R_desired
def rotation_angle(R_a, R_b):
    """Angle (rad) of the rotation that brings frame R_a onto frame R_b."""
    cos_angle = (np.trace(R_a.T @ R_b) - 1.0) / 2.0                                              # every rotation can be described as an angle θ about an axis,
    return float(np.arccos(np.clip(cos_angle, -1.0, 1.0)))                                       # and the trace of its matrix is always 1 + 2 cos θ.
                                                                                                 # Hence cos θ = (trace − 1) / 2 and θ = arccos(…)

#Used to multiply a vector in order to rotate it by theta about z (In LAB the gripper is rotated wrt the last joint)
def rot_z(angle):
    """Rotation matrix about the z axis (angle in rad)."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# [NEW 02/11/2026] rotations about x and y, used to build a freely chosen target orientation (--target-rpy)
def rot_x(angle):
    """Rotation matrix about the x axis (angle in rad)."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(angle):
    """Rotation matrix about the y axis (angle in rad)."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def main():
    parser = argparse.ArgumentParser(description="Franka FR3 - EEc position and orientation with 3 point pairs (H3)")

    # Simulation
    parser.add_argument("--timestep", type=float, default=0.001,
                        help="Physics timestep in s (default 0.001 = 1 kHz, like Franka FCI)")
    parser.add_argument("--headless", action="store_true",
                        help="Run without the MuJoCo viewer")
    parser.add_argument("--duration", type=float, default=20.0,
                        help="Duration in s (<= 0 runs indefinitely)")
    parser.add_argument("--print-period", type=float, default=0.5,
                        help="Period in s of the status print (position and orientation error)")
    # [NEW 29/10/2026] viewer refresh rate
    parser.add_argument("--render-hz", type=float, default=30.0,
                        help="Viewer refresh rate in Hz (only without --headless);")

    # Control: TOTAL values, divided among the 3 point pairs 
    parser.add_argument("--stiffness", type=float, default=300.0,
                        help="TOTAL spring stiffness in N/m (each of the 3 pairs gets 1/3)")
    parser.add_argument("--damping", type=float, default=30.0,
                        help="TOTAL damper coefficient in N*s/m (each of the 3 pairs gets 1/3)")
    parser.add_argument("--max-force", type=float, default=15.0,
                        help="TOTAL spring force saturation in N, per axis (each of the 3 pairs gets 1/3)")

    # Target for TCP wrt we define Q1,Q2,Q3 
    parser.add_argument("--target", type=float, nargs=3, default=[0.50, 0.10, 0.40], metavar=("X", "Y", "Z"),
                        help="Desired TCP position r* in m, world/base frame")
    parser.add_argument("--target-yaw", type=float, default=0.0,
                        help="Additional rotation in deg of the target triangle about the vertical axis through r* "
                             "(0 = keep the initial orientation)")
    # [NEW 02/11/2026] freely chosen target orientation, not a continuation of the initial pose as old experiment
    parser.add_argument("--target-rpy", type=float, nargs=3, default=None, metavar=("ROLL", "PITCH", "YAW"),
                        help="If given: FIXED gripper orientation in deg (roll about x, pitch about y, yaw about z of the base), "
                             "applied to the reference 'tool pointing down, finger line along the base x axis'. "
                             "E.g. 0 0 -45 = pointing down with the fingers at -45 deg (= home with --tool-yaw 90). "
                             "--target-yaw is then ignored")
    parser.add_argument("--max-start-angle", type=float, default=60.0,
                        help="Safety: do not start if the target orientation is farther than this from the initial one (deg)")

    # EEc and tool geometry [NEW PART]
    parser.add_argument("--offset", type=float, default=0.1034,  # Franka Hand default; in the lab (27/10) Desk said 0.244
                        help="Flange -> TCP distance along the flange z axis, in m")
    parser.add_argument("--arm-length", type=float, default=0.15,
                        help="Distance in m of P1 and P2 from the TCP along the finger axis (virtual arms)")
    parser.add_argument("--p3-length", type=float, default=0.244,
                        help="Distance in m of P3 from the TCP along the tool axis, towards the flange and beyond "
                             "(virtual arm; 0.244 = on the flange, 0.7 used in the lab on 28/10)")
    parser.add_argument("--tool-yaw", type=float, default=0.0,
                        help="Rotation in deg of the gripper about the flange z axis w.r.t. fr3_link7 (finger axis direction)")

    # [NEW 29/10/2026] model with the real gripper (Robotiq 2F-140) for the simulation and the viewer
    parser.add_argument("--scene", type=str, default=None,
                        help="MuJoCo scene XML to load (default: menagerie franka_fr3/scene.xml, WITHOUT gripper), "
                             "e.g. ~/Scrivania/Tesi/01_MuJoCo/04_Fr3_Gripper/scene_fr3_robotiq.xml")
    
    # [NEW 06/11/2026] gripper in the viewer (needs the scene with the Robotiq, e.g. fr3_robotiq/scene_fr3_robotiq.xml)
    parser.add_argument("--gripper", type=str, default="open",
                        help="Simulated gripper: open / closed / value of finger_joint 0-0.7 (ignored with --gripper-topic)")
    parser.add_argument("--gripper-topic", type=str, default=None,
                        help="Follow the real gripper: topic with the opening in m (e.g. /gripper/current_distance)")

    # [NEW 01/11/2026] VMC spring on the shoulder (fr3_link1): the robot "faces" a point, e.g. the box centre
    parser.add_argument("--base-target", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                        help="Point the shoulder (fr3_link1) is pulled to face, e.g. the box centre, in m (off if not given)")
    parser.add_argument("--base-arm", type=float, default=0.3,
                        help="Distance in m of the shoulder site from the joint 1 axis (virtual arm)")
    # [NEW 02/11/2026] direction of the shoulder arm in the fr3_link1 frame: 0 = x axis of link1 (arm plane faces the point),
    # 90 = y axis of link1 (= axis of joint 2: the joint 2 axis faces the point, i.e. q1 rotated by 90 deg)
    parser.add_argument("--base-arm-angle", type=float, default=-90,  # If +90 then shoulder near to the target
                        help="Angle in deg of the shoulder VIRTUAL arm about the joint 1 axis, in the fr3_link1 frame (0 = x, 90 = y)")
    parser.add_argument("--base-stiffness", type=float, default=50.0, help="Shoulder spring stiffness in N/m")
    parser.add_argument("--base-damping", type=float, default=5.0, help="Shoulder damper in N*s/m")
    parser.add_argument("--base-max-force", type=float, default=5.0, help="Shoulder spring saturation in N, per axis")
    # [NEW 02/11/2026] the shoulder faces the TCP target r* (the arm plane contains the target) instead of a fixed point
    parser.add_argument("--base-follow-target", action="store_true",
                        help="Shoulder spring towards r* (follows the target, e.g. the camera one); used if --base-target is not given")

    # [NEW 02/11/2026] joint limit barriers: a ReLU spring per joint, active only within the tolerance from each limit
    parser.add_argument("--no-joint-limits", action="store_true",
                        help="Disable the joint limit barriers (on by default)")
    parser.add_argument("--joint-limit-tolerance", type=float, default=0.25,
                        help="Distance in rad from each joint limit where the barrier switches on")
    parser.add_argument("--joint-limit-torque", type=float, nargs=2, default=[20.0, 5.0], metavar=("BIG", "SMALL"),
                        help="Barrier torque in Nm reached at the limit: joints 1-4 (BIG), joints 5-7 (SMALL)")
    parser.add_argument("--joint-limit-damping", type=float, default=2.0,
                        help="Barrier damping in Nm*s/rad, ONLY WHILE moving towards the limit")

    # ROS 2 (real robot)
    parser.add_argument("--update-state", action="store_true",
                        help="Read the real robot joint state from ROS")
    parser.add_argument("--publish-torques", action="store_true",
                        help="Publish computed joint torques to ROS")
    parser.add_argument("--sub-topic", type=str, default="/robot1/franka/joint_states",  # [05/11] new driver (franka_ros2_humble)
                        help="Topic with the real robot JointState")
    parser.add_argument("--torque-pub-topic", type=str, default="/robot1/torque_subscriber_controller/external_torques",  # [05/11]
                        help="Topic where torques are published")
    parser.add_argument("--torque-mode", type=str, default="vmc", choices=["total", "vmc"],
                        help="'vmc' = VMC torques only, 'total' = VMC + gravity/Coriolis")
    parser.add_argument("--pub-rate", type=float, default=0.0,     # [05/11] 0 = publish immediately (Omar's update)
                        help="Torque publishing rate in Hz; 0 (default) = publish right after each control step")
    parser.add_argument("--reliable", action="store_true",          # [05/11] Omar's update: BEST_EFFORT by default
                        help="Use RELIABLE QoS instead of the default BEST_EFFORT (depth 1)")
    parser.add_argument("--max-start-distance", type=float, default=0.20,    
                        help="Safety: do not start if the real TCP is farther than this from r* (m)")

    args = parser.parse_args()

    use_base = args.base_target is not None or args.base_follow_target   # [NEW 02/11/2026] shoulder spring on/off
 

    # ------------------------------------------------------------------
    # Model: menagerie FR3 + 4 sites on fr3_link7 (TCP, P1, P2, P3)
    # ------------------------------------------------------------------
    # [NEW 29/10/2026] optional scene with the gripper: the VMC sites stay on fr3_link7 (same --offset / --tool-yaw)
    if args.scene is None:
        scene_xml = resolve_menagerie_path() / "franka_fr3" / "scene.xml"
    else:
        scene_xml = Path(args.scene).expanduser()   # expanduser: "~" -> /home/<user>
    print(f"Scene: {scene_xml}")

    spec = mujoco.MjSpec.from_file(str(scene_xml))
    link7 = spec.body("fr3_link7")                          #find the body trough the name

    tcp_local = np.array([0.0, 0.0, FLANGE_Z + args.offset])               # TCP in the fr3_link7 frame
    finger_axis = rot_z(np.deg2rad(args.tool_yaw)) @ np.array([1.0, 0.0, 0.0])  # finger axis in the fr3_link7 frame (in LAB -45°)

    sites_local = {
        "eec": tcp_local,                                     # TCP: no spring, used for prints and safety checks
        "p1": tcp_local + args.arm_length * finger_axis,      # virtual arm on one side of the fingers
        "p2": tcp_local - args.arm_length * finger_axis,      # virtual arm on the other side
        "p3": tcp_local - np.array([0.0, 0.0, args.p3_length]),   # on the tool axis, p3_length ABOVE the TCP (virtual arm)
    }
    colors = {"eec": [0, 1, 0, 1], "p1": [1, 0, 0, 1], "p2": [1, 0, 0, 1], "p3": [0, 0, 1, 1]}
    for name, pos in sites_local.items():
        link7.add_site(name=name, pos=pos.tolist(), size=[0.01, 0, 0], rgba=colors[name])  # .add Change the .xml

    # [NEW 01/11/2026] site on fr3_link1, base_arm in front of the joint 1 axis (x axis of link1)
    if use_base:
        base_dir = np.deg2rad(args.base_arm_angle)                         # [NEW 02/11/2026] arm direction in the link1 frame
        spec.body("fr3_link1").add_site(name="base_arm", pos=[args.base_arm * np.cos(base_dir), args.base_arm * np.sin(base_dir), 0.0], #Conversion between polar to cartesian coordiante, z=0 always
                                        size=[0.015, 0, 0], rgba=[0, 0, 1, 1])
#........................................................................
    # Compile the modified model and create its data --VIRTUAL ROBOT--
    model = spec.compile()
    model.opt.timestep = args.timestep                               # dt=0.001 s = 1 kHz
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION  # menagerie position actuators off: torques via qfrc_applied
                                                                     # (gripper actuators off too: its fingers are held by the equality constraints)

    data = mujoco.MjData(model)                                      # Creates the default arrays of qpos and qvel 
                                                                     # with unusual values (this is the reason why we use mj_resetDataKeyframe)

    mujoco.mj_resetDataKeyframe(model, data, 0)                     # Simulated robot pose "home": 0 = chosen index among the possible keyframe indexes. 0 corresponds to home <key name="home" qpos="0 0 0 -1.57079 0 1.57079 -0.7853" ctrl="..."/>
                                                                    # data.qvel=0, data.ctrl=0 , gripper orientation that is not linked with the real robot right now
    mujoco.mj_forward(model, data)

    # [NEW 06/11/2026] equality that drives the fingers (only in the scene with the gripper)
    try:
        gripper_eq_id = model.equality("gripper_position").id
    except KeyError:
        gripper_eq_id = None
    if gripper_eq_id is not None:
        q_grip = {"open": 0.0, "closed": 0.7}.get(args.gripper)
        if q_grip is None:
            q_grip = float(np.clip(float(args.gripper), 0.0, 0.7))
        model.eq_data[gripper_eq_id, 0] = q_grip 
#........................................................................

    # [NEW 02/11/2026] joint limit barriers on the 7 arm joints (ranges from the model, i.e. the FR3 hardware limits)
    arm_joints = [f"fr3_joint{i}" for i in range(1, 8)]
    limits = None
    if not args.no_joint_limits:   # = if true named if you write it in terminal
        big, small = args.joint_limit_torque
        limits = add_joint_limit_springs(model, tolerance=args.joint_limit_tolerance,
                                         max_torque=[big] * 4 + [small] * 3,       # joints 1-4 are the big ones (87 Nm), 5-7 small (12 Nm)
                                         damping=args.joint_limit_damping, joint_names=arm_joints)
        print(f"Joint limit barriers ON: tolerance {args.joint_limit_tolerance} rad, max torque {big}/{small} Nm")


    arm_qpos = [model.jnt_qposadr[model.joint(n).id] for n in arm_joints]      # used in status() for the closest limit (only print)
    arm_range = np.array([model.jnt_range[model.joint(n).id] for n in arm_joints]) # only print

    # Find the site ids
    eec_id = model.site("eec").id
    point_ids = [model.site(name).id for name in ("p1", "p2", "p3")]

    # [NEW 29/10/2026] if the scene has the gripper TCP site ("tcp"), compare it with our EEc and finger axis
    # Necessary to undesrtand if the real gripper is orientated as the virtual one
    try:
        tcp_model_id = model.site("tcp").id
    except KeyError:                                   # menagerie scene: no gripper, nothing to compare
        tcp_model_id = None
    if tcp_model_id is not None:
        link7_id = model.body("fr3_link7").id
        R7 = data.xmat[link7_id].reshape(3, 3)   # Orientation of link 7 in the world frame: rotation part R of the homogeneous transformation from the base to link 7
                                                 # MuJoCo saves it as 9 numbers, so reshape(3, 3) is needed
        tcp_model_world = data.site_xpos[tcp_model_id] - data.xpos[link7_id]   # vector from the fr3_link7 origin to the model TCP, world frame
        tcp_model_local = R7.T @ tcp_model_world                                # same vector in the fr3_link7 frame
        closing_axis = R7.T @ data.site_xmat[tcp_model_id].reshape(3, 3)[:, 0]  # axis that passes through the two fingers = closing axis, in the fr3_link7 frame
                                                                                # it corresponds to the x axis of "tcp", i.e. the first column of data.site_xmat

        angle = np.degrees(np.arccos(np.clip(abs(closing_axis @ finger_axis), 0.0, 1.0)))  # abs: +x and -x are the same finger line
        print(f"Gripper model: flange -> TCP = {tcp_model_local[2] - FLANGE_Z:.4f} m (our --offset = {args.offset})")
        print(f"Gripper model: angle between closing axis and our finger_axis = {angle:.1f} deg (should be 0)")
   


    # ------------------------------------------------------------------
    # Virtual mechanism: 3 pairs P_i (on the tool) <-> Q_i (fixed in space)
    # ------------------------------------------------------------------
    r_star = np.array(args.target, dtype=float) # Desired points x, y, z in meters, world ref frame. 
    k_pair = args.stiffness / N_PAIRS
    d_pair = args.damping / N_PAIRS
    f_pair = args.max_force / N_PAIRS

    targets = []
    connections = []
    for i, sid in enumerate(point_ids, start=1):

        source = MuJoCoSite(sid, f"P{i}")  #P1,P2 and P3 

        # Placeholder position: the real targets are set by set_targets() before the loop
        target = StaticObject(ObjectState(np.zeros(3), linear_velocity=np.zeros(3)), name=f"Q{i}")  #Target==r_star
        targets.append(target)
        
        connections.append(VirtualConnection(
            source=source,
            target=target,
            components=[TanhSpring(stiffness=k_pair, max_force=f_pair),
                         LinearDamper(damping=d_pair)],
            name=f"P{i}_to_Q{i}",
        ))

    # [NEW 01/11/2026] shoulder spring: a point on fr3_link1 has only one DOF (q1), so its spring produces torque
    # only on joint 1 
    if use_base:
        base_id = model.site("base_arm").id
        # [NEW 02/11/2026] fixed point (--base-target) or the TCP target r* (--base-follow-target, updated in set_targets)
        base_point = np.array(args.base_target, dtype=float) if args.base_target is not None else r_star.copy()
        base_target = StaticObject(ObjectState(base_point, linear_velocity=np.zeros(3)), name="box")
        connections.append(VirtualConnection(
            source=MuJoCoSite(base_id, "B"),
            target=base_target,
            components=[TanhSpring(stiffness=args.base_stiffness, max_force=args.base_max_force),
                        LinearDamper(damping=args.base_damping)],
            name="B_to_box",
        ))
    mechanism = VirtualMechanism(connections=connections)

    # [NEW 02/11/2026] set_targets() rewritten: the orientation can be relative to the initial pose (as before)
    # or freely chosen (--target-rpy); the triangle is built from the site positions in the fr3_link7 frame
    def set_targets():
        """Build the fixed triangle Q from the pose of the tool triangle P:
        Q_i = r* + R_extra (P_i - TCP), i.e. same shape, TCP moved to r*,
        orientation = current one rotated by --target-yaw about the vertical axis.
        [NEW 02/11/2026] General form: Q_i = r* + R_desired (P_i - TCP), with P_i - TCP expressed in the fr3_link7 frame.
        - default: R_desired = current orientation rotated by --target-yaw about the vertical axis
        - --target-rpy: R_desired chosen freely, independent of the initial pose"""
        if args.target_rpy is None:
            R_now = data.site_xmat[eec_id].reshape(3, 3)                  # current orientation of the fr3_link7 / TCP frame
            R_extra = rot_z(np.deg2rad(args.target_yaw))
            R_desired = R_extra @ R_now                                     # desired orientation of the tool frame
        else:
            roll, pitch, yaw = np.deg2rad(args.target_rpy)
            pointing_down = np.diag([1.0, -1.0, -1.0])                     # gripper z down, finger line along the base x axis
            R_gripper = rot_z(yaw) @ rot_y(pitch) @ rot_x(roll) @ pointing_down   # desired gripper frame (x = finger line, z = approach)
            R_desired = R_gripper @ rot_z(np.deg2rad(-args.tool_yaw))      # back to the fr3_link7 frame (fingers are at tool_yaw in link7)
        q_points = []
        for target, name in zip(targets, ("p1", "p2", "p3")):            # zip: Python built-in function that iterates over lists in parallel;
                                                                          # at each cycle it takes the elements in the same position from each list (here: Q_i with P_i). Target[Q1 Q2 Q3], names=[p1 p2 p3]
            q = r_star + R_desired @ (sites_local[name] - tcp_local)
            target.set_state(ObjectState(q, linear_velocity=np.zeros(3)))
            q_points.append(q)
        if use_base and args.base_target is None:                          # shoulder follows the TCP target
            base_target.set_state(ObjectState(r_star.copy(), linear_velocity=np.zeros(3)))
        return np.array(q_points), R_desired

    # ------------------------------------------------------------------
    # ROS bridge (only if a ROS flag is on)
    # ------------------------------------------------------------------
    use_ros = args.update_state or args.publish_torques
    if use_ros:
        synchronizer = RobotStateSynchronizer(model)

        bridge = RobotROSBridge(
            synchronizer=synchronizer,
            sub_topic=args.sub_topic if args.update_state else None,
            pub_torque_topic=args.torque_pub_topic if args.publish_torques else None,
            pub_rate_hz=args.pub_rate,
            reliable=args.reliable,
        )
        bridge.start()
    #NEW [06/11/2026] gripper bridge 
    follower = None
    if args.gripper_topic and gripper_eq_id is not None:
        follower = GripperFollower(args.gripper_topic)   # ROS 2 subscriber, own thread
        print(f"Gripper: following {args.gripper_topic}")

    # SAFETY CHECK: wait for the first real robot state before building the targets and starting.
    # Until then data contains the simulated home pose, not the real one; if no state arrives -> stop.
    if args.update_state:
        t0 = time.perf_counter()
        while not bridge.apply_incoming_state(data):      # Inside apply_incoming_state function there is also mj_forward to update also the virtual robot
            if time.perf_counter() - t0 > 5.0:
                print(f"No robot state received on {args.sub_topic} within 5 s: stopping.")
                bridge.stop()
                return
            time.sleep(0.01)


        # Here the while ended by itself: the real state is in data     
        print(f"Received robot state. Real TCP position: {data.site_xpos[eec_id]}")
        
        # Safety check: the target must not be too far from the real EEc position
        dist0 = np.linalg.norm(r_star - data.site_xpos[eec_id])
        if dist0 > args.max_start_distance:
            print(f"Target too far from TCP ({dist0:.3f} m > {args.max_start_distance:.2f} m): stopping.")
            bridge.stop()
            return

    # Targets built from the initial pose (real one with --update-state, home otherwise)
    q_points, R_desired = set_targets()
    # [OLD 02/11/2026] target points: now visible in the viewer (orange spheres)
    # for i, q in enumerate(q_points, start=1):
    #     print(f"Q{i} (target): {q}")

    # [NEW 02/11/2026] safety check on the orientation: with a freely chosen orientation the rotation can be large
    angle0 = np.degrees(rotation_angle(data.site_xmat[eec_id].reshape(3, 3), R_desired))
    print(f"Initial orientation error: {angle0:.1f} deg")
    if angle0 > args.max_start_angle:
        print(f"Target orientation too far ({angle0:.1f} deg > {args.max_start_angle:.1f} deg): stopping.")
        if use_ros:
            bridge.stop()
        return


    def step_iteration():
        """Read the state from ROS, compute the torques, publish them and
            advance the simulation by one step (mj_step)."""
        
        #[NEW 06/11/2026] Virtual grippers follow the real one 
        if follower is not None and follower.q is not None:   # latest real opening -> model fingers
            model.eq_data[gripper_eq_id, 0] = follower.q


        if args.update_state:                        # set to True from the terminal: python3 examples/thesis/H3.py --update-state --publish-torques
            bridge.apply_incoming_state(data)        # if a message arrives from the bridge ROS -> q, q_dot from ROS overwrite the simulated ones in data (+ mj_forward)
                                                     #If not update_state, meaning no connection with real robot, weeu compite mj_step only in simulation.

        data.qfrc_applied[:] = 0.0                   # set all the joint torques to zero (apply SUMS into qfrc_applied)
        mechanism.apply(model, data)                 # compute qfrc_applied = sum_i J_Pi^T f_i over the 3 point pairs,
                                                     # but it's not applied yet; computed at each dt = 0.001 s
        if limits is not None:                       # [NEW 02/11/2026] + joint limit barriers (joint space, summed into qfrc_applied)
            limits.apply(model, data)

        # Reading the 7 torques computed by .apply
        if args.publish_torques:
            tau = data.qfrc_applied[synchronizer.qvel_indices].copy()  # copy because here we are considering two different robots: the real one and the MuJoCo one

            # g(q) and Coriolis to the REAL robot if necessary
            if args.torque_mode == "total":
                tau += data.qfrc_bias[synchronizer.qvel_indices]

            bridge.publish(data, torques=tau)        # publishing through the ROS bridge from MuJoCo to the real Franka

        data.qfrc_applied[:] += data.qfrc_bias       # + gravity/Coriolis for the simulated MuJoCo robot only (always necessary)
        mujoco.mj_step(model, data)

    # [NEW 29/10/2026] status() returns a string, draw() adds targets and springs to the viewer, loop via run_loop()
    def status():
        """Status line printed: TCP position error and orientation error."""

        pos_err = np.linalg.norm(r_star - data.site_xpos[eec_id])
        rot_err = np.rad2deg(rotation_angle(data.site_xmat[eec_id].reshape(3, 3), R_desired))
        # [NEW 02/11/2026] joint closest to its limit and its margin (the barrier is active when margin < tolerance)
        q = data.qpos[arm_qpos]
        margins = np.minimum(q - arm_range[:, 0], arm_range[:, 1] - q)
        j = int(np.argmin(margins))
        return (f"TCP error: {1000 * pos_err:7.2f} mm | orientation error: {rot_err:6.2f} deg"
                f" | closest limit: q{j + 1} {margins[j]:.2f} rad")

    def draw(scene):
        """Extra geometry in the viewer: targets Q_i (spheres), springs P_i-Q_i (segments), r* (small sphere)."""

        draw_sphere(scene, r_star, 0.012, [0.0, 1.0, 0.0, 0.6])                        # r*: green

        # [NEW 02/11/2026] virtual arms: grey line from where each arm starts, red point at its end
        for sid in point_ids:
            draw_segment(scene, data.site_xpos[eec_id], data.site_xpos[sid], 0.004, [0.6, 0.6, 0.6, 0.9])  # TCP -> P_i: grey
            draw_sphere(scene, data.site_xpos[sid], 0.015, [1.0, 0.0, 0.0, 1.0])                         # P_i: red
        for target, sid in zip(targets, point_ids):
            q = target.state(model, data).position
            draw_sphere(scene, q, 0.015, [1.0, 0.5, 0.0, 0.8])                         # Q_i: orange
            draw_segment(scene, data.site_xpos[sid], q, 0.003, [1.0, 1.0, 0.0, 0.8])   # spring P_i-Q_i: yellow

        # [NEW 01/11/2026] shoulder spring: virtual arm (grey) and B (red), box centre (blue), spring (light blue)
        # [NEW 02/11/2026] the two "if use_base" blocks merged into one
        if use_base:
            joint1_axis_point = data.xpos[model.body("fr3_link1").id]          # origin of fr3_link1, on the joint 1 axis
            draw_segment(scene, joint1_axis_point, data.site_xpos[base_id], 0.004, [0.6, 0.6, 0.6, 0.9])  # axis -> B: grey
            draw_sphere(scene, data.site_xpos[base_id], 0.015, [1.0, 0.0, 0.0, 1.0])                      # B: red
            base_point_now = base_target.state(model, data).position       # [NEW 02/11/2026] fixed point or r*
            draw_sphere(scene, base_point_now, 0.02, [0.0, 0.3, 1.0, 0.8])
            draw_segment(scene, data.site_xpos[base_id], base_point_now, 0.003, [0.0, 0.6, 1.0, 0.8])

    # ------------------------------------------------------------------
    # Real-time loop (vmc_common.run_loop): headless on the control PC, with viewer on the GPU PC
    # ------------------------------------------------------------------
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

    if follower is not None:
        follower.stop()         #Stop bridge for the gripper node
    if use_ros:
        bridge.stop()


if __name__ == "__main__":
    main()
