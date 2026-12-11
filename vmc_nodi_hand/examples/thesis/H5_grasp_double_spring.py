#!/usr/bin/env python3
"""H5 DOUBLE SPRING (pick & place of the ball with FIELDS): grasp, carry and release.

Idea: the only thing we give the robot is the TARGET of the fingertips. Everything else is a field of the
virtual mechanism, function of what is measured now (no phases, no trajectory in time):

  attractor   3 point pairs P_i <-> Q_i as in H3/H4 (position + orientation), Q_i FIXED on the fingertip goal,
              two springs in parallel per pair: a stiff one with a low force (precision near the goal) and a soft
              one with a higher force (pull from far away)
  funnel      repulsive floor at carry height with a steep hole above the goal (vmc_fields.FunnelRepulsion):
              far from the goal the hand stays high, it can go down only when it is above the goal
  table       one-sided repulsion from the table plane on the fingertips (vmc_fields.PlaneRepulsion)
  camera      repulsive bump around the Zivid on TCP and wrist (GaussianSpring with negative stiffness)

Fingertip goal (measurements -> goal):
  hand holding an object                    -> drop point (--drop X Y), on the table
  hand empty, valid ball outside drop zone  -> ball: x, y of the centre; TCP --grasp-below-centre under the measured
                                               centre, never lower than --tip-clearance above the table
  otherwise (no ball / ball delivered)      -> start pose ("home")
The funnel is centred on the goal: when the goal changes (object grasped, object released) the hand is suddenly
"far from the hole", the floor pushes it up to the carry height, and it goes down again only above the new goal.

Attractor: the target triangle Q_i is placed on the goal itself. Far from the
goal the stiff spring is saturated and only the soft spring keeps growing: the pull is limited without moving the
targets. The funnel keeps the hand up until it is above the goal.

Gripper (position control with force limit, as gripper_node.py; no VMC on the fingers yet):
  hand empty                               -> --grasp-width (0.086 m)
  fingertips at the grasp point and still  -> close (latched; reopened if the fingers close on nothing)
  holding and fingertips at the drop point -> open
"Holding" is a measurement: /gripper/object_detected on the real gripper; in simulation, fingers stopped on
something before closing completely. After a release or a missed grasp the ball is used again only when the
camera gives a NEW measurement.

Fingertips: [NEW 23/11/2026] the TCP site (--offset, 0.262 m) is the fingertip position with the gripper CLOSED
on the object (model with adapter: 0.244 open, 0.255 at 100 mm, 0.262 at ~65 mm, 0.268 closed). Goal, fields and
attractor all use the TCP: with the hand open the real fingertips are ~8 mm ABOVE it (safe side for the table),
and the arm does not move while the fingers close around the grasp point. The model fingers only follow the real
gripper for the viewer.

[[NEW 18/11/2026] Commands that worked (explicit values).

Lab, PC GPU, repo root, venv vmc + ROS environment; camera and gripper nodes already running.
Lab test 16/11 (5 automatic cycles in a row). ROBOT MOVES: Omar present, stop in hand.
(Dry run: add --torque-pub-topic /prova/coppie)
  python3 examples/thesis/H5_grasp_double_spring.py --update-state --publish-torques --scene examples/thesis/fr3_robotiq/scene_h5.xml --table-z 0.0156 --drop 0.57 -0.23 --command-gripper --grasp-width 0.10 --gripper-kp 100 --gripper-torque 5 --stiffness 1500 --max-force 2 --soft-stiffness 150 --soft-force 9 --damping 40 --funnel-force 20 --funnel-slope 2.5 --table-force 15 --tip-clearance 0.02 --table-d0 0.012 --close-tol 0.015 --drop-tol 0.015

Laptop simulation, from examples/thesis/ (ball centre on the table = 0.0156 + 0.033 = 0.0486).
High gains: SIMULATION ONLY, not for the robot.
  python3 H5_grasp_double_spring.py --scene fr3_robotiq/scene_h5.xml --sim-ball 0.627 0.085 0.0486 --drop 0.57 -0.23 --table-z 0.0156 --stiffness 5000 --max-force 3 --soft-stiffness 300 --soft-force 15 --carry-height 0.20 --funnel-slope 4 --floor-speed 0.5 --funnel-force 40
Two uses of MuJoCo in this file, do not confuse them:
  - LAPTOP SIMULATION (no --update-state): MuJoCo IS the robot, the ball and the gripper. Everything is simulated.
  - REAL ROBOT (--update-state): MuJoCo is only the kinematic model of the real robot. At every step the 7 arm
    joints are overwritten with /joint_states; it is used to compute positions, Jacobians and the VMC torques,
    and for the viewer. The model fingers are NOT in /joint_states: they are moved by finger_torque() to
    follow the measured opening of the real gripper, so the fingertip position in the model stays right.
Lines and variables marked [LAPTOP SIM ONLY] are not used with the real robot.
"""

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
from vmc_fields import FunnelRepulsion, PlaneRepulsion, camera_repulsion   # same folder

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

FLANGE_Z = 0.107        # position of the flange along the z axis of fr3_link7, in m
N_PAIRS = 3             # number of point pairs: total gains are divided among them
GRIP_MAX_WIDTH = 0.140  # same linear map as gripper_node.py: width 0.140 m (open) ... 0 (closed)
GRIP_Q_CLOSED = 0.7     # finger_joint of the model: 0 (open) ... 0.7 rad (closed)

#-----------------SUPPORT FUNCTION--------------------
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


def width_to_q(width):
    """Opening [m] -> finger_joint angle of the model (linear, as the rPR map of gripper_node.py)."""
    return GRIP_Q_CLOSED * (1.0 - np.clip(width, 0.0, GRIP_MAX_WIDTH) / GRIP_MAX_WIDTH)


def q_to_width(q):
    return GRIP_MAX_WIDTH * (1.0 - np.clip(q, 0.0, GRIP_Q_CLOSED) / GRIP_Q_CLOSED)
#------------------------------------------------------------------

class BallTarget:
    """Filtered ball measurements, written by the ROS thread and read by the control loop.

    A measurement becomes the new ball position only if:
      1. it agrees within confirm_tol with the PREVIOUS measurement (two consecutive captures;
         confirm_tol <= 0: single shot, no confirmation),
      2. the ball centre is inside the workspace box.
    """

    def __init__(self, confirm_tol, workspace):
        self.confirm_tol = confirm_tol   #  Confimration tolerance: two consecutive measures have to distance less than this valure to be accept
        self.ws = np.asarray(workspace, dtype=float).reshape(3, 2)   # [[xmin, xmax], [ymin, ymax], [zmin, zmax]] == Workspace box base frame
        self._lock = threading.Lock()   # Lock: update_ball() runs in the ROS thread (camera message received), get_ball() runs in the VMC control loop.
                                        # The lock lets only one of them in at a time, so the loop never reads a half-written update e.g. the new ball with the old t_last_ball_accepted).
        self._candidate = None          # previous measurement, waiting for confirmation
        self.ball = None                # last accepted ball centre, base frame [m]
        self.t_last_ball_accepted = None              # perf_counter time of the last accepted ball
        self.n_rejected = 0             # count the number of rejected meausure

    def update_ball(self, p_ball):
        """Called for every new measurement (ROS callback, fake camera, or twice with --fixed-ball)."""
        p_ball = np.array(p_ball, dtype=float)   # [NEW 23/11/2026] COPY: the fake camera passes data.xpos (a view)
        with self._lock:
            # [NEW 20/11/2026] confirm_tol <= 0: single-shot mode, every measurement is accepted (only workspace check)
            if self.confirm_tol <= 0:
                confirmed = True
            else:
                confirmed = (self._candidate is not None
                             and np.linalg.norm(p_ball - self._candidate) < self.confirm_tol)
            self._candidate = p_ball
            if not confirmed:
                return
            if np.any(p_ball < self.ws[:, 0]) or np.any(p_ball > self.ws[:, 1]):
                self.n_rejected += 1
                return
            self.ball = p_ball
            self.t_last_ball_accepted = time.perf_counter()

    def get_ball(self):
        """Return (ball, t_last_ball_accepted) of the last accepted ball, or (None, None)."""
        with self._lock:
            if self.ball is None:
                return None, None
            return self.ball.copy(), self.t_last_ball_accepted


def main():
    parser = argparse.ArgumentParser(description="Franka FR3 - H5: pick & place of the ball with repulsive fields")

    # --------------------------------------------------------------------------------------------------
    # SIMULATION ONLY (laptop, no real robot)
    # --------------------------------------------------------------------------------------------------
    sim = parser.add_argument_group("SIMULATION ONLY (laptop, no real robot)")
    sim.add_argument("--sim-ball", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                     help="Physical ball at this position + fake camera (grasp test in simulation)")
    sim.add_argument("--sim-cam-period", type=float, default=0.5, help="Period of the fake camera in s")
    sim.add_argument("--sim-occlusion", type=float, default=0.10,
                     help="Fake camera: no measurement when the TCP is closer than this to the ball axis "
                          "and less than 25 cm above it (m)")
    # (--fixed-ball also works with --update-state: real robot, no camera, ball position given by hand)
    sim.add_argument("--fixed-ball", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                     help="No camera and no physical ball: fixed ball centre in m (reach test)")
    # --------------------------------------------------------------------------------------------------

    # MuJoCo loop / viewer: used in simulation AND with the real robot
    parser.add_argument("--timestep", type=float, default=0.001, help="Physics timestep in s (1 kHz)")
    parser.add_argument("--headless", action="store_true", help="Run without the MuJoCo viewer")
    parser.add_argument("--duration", type=float, default=0.0, help="Duration in s (<= 0 runs indefinitely)")
    parser.add_argument("--print-period", type=float, default=0.5, help="Period in s of the status print")
    parser.add_argument("--render-hz", type=float, default=30.0, help="Viewer refresh rate in Hz")

    # Attractor: TOTAL values, divided among the 3 point pairs. Defaults = values that worked in H4 (13/11)
    # Attractor: two springs in parallel per pair. TOTAL values, divided among the 3 pairs. Defaults = lab 16/11
    parser.add_argument("--stiffness", type=float, default=1500.0,
                        help="Stiff spring: TOTAL stiffness in N/m (high stiffness, low force: precision near the goal)")
    parser.add_argument("--max-force", type=float, default=2.0, help="Stiff spring: TOTAL force saturation in N, per axis")
    parser.add_argument("--soft-stiffness", type=float, default=150.0,
                        help="Soft spring: TOTAL stiffness in N/m (low stiffness, higher force: pull from far away)")
    parser.add_argument("--soft-force", type=float, default=9.0, help="Soft spring: TOTAL force saturation in N, per axis")
    parser.add_argument("--damping", type=float, default=40.0, help="TOTAL damper coefficient in N*s/m (robot: 30-40)")

    # Ball from the camera (zivid_ball_node.py)
    # [NEW 17/11/2026] renamed --target-topic -> --ball-topic (the old name still works)
    parser.add_argument("--ball-topic", "--target-topic", dest="ball_topic", type=str, default="/h4/ball_pose",
                        help="Ball centre topic (geometry_msgs/PoseStamped, fr3_link0, m) from zivid_ball_node.py")
    parser.add_argument("--confirm-tol", type=float, default=0.01,
                        help="Two consecutive measurements must agree within this distance (m) to be accepted. "
                             "<= 0: single-shot, every measurement is accepted (more reactive, no protection "
                             "against a false detection)")
    parser.add_argument("--workspace", type=float, nargs=6, default=[0.25, 0.85, -0.45, 0.45, 0.02, 0.40],
                        metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"),
                        help="Box (base frame, m) the BALL CENTRE must be inside, otherwise it is rejected")
    # [NEW 23/11/2026] TEMPORARY PATCH for the camera calibration error (explicit, so it can be removed)
    parser.add_argument("--camera-offset", type=float, nargs=3, default=[0.0086, 0.0030, 0.0182],
                        metavar=("DX", "DY", "DZ"),
                        help="TEMPORARY PATCH, NOT A DESIGN PARAMETER: camera calibration error (m, base frame), "
                             "SUBTRACTED from every ball measured by the REAL camera (topic --ball-topic). "
                             "Default = camera - robot from the touch test of 16/11 at ONE point, mostly along "
                             "the optical axis (the camera sees the ball ~2 cm too close). Not applied to "
                             "--sim-ball / --fixed-ball. Set 0 0 0 after a new calibration; if the error changes "
                             "across the table, a constant offset is not enough: recalibrate.")
    parser.add_argument("--wait-target", type=float, default=10.0,
                        help="At start, wait at most this many seconds for the first valid ball")
    parser.add_argument("--target-timeout", type=float, default=2.0,
                        help="Status warning if no new valid ball for this many seconds (the last one is kept)")

    # Task geometry
    parser.add_argument("--ball-radius", type=float, default=0.033, help="Ball radius in m")
    parser.add_argument("--table-z", type=float, default=None,
                        help="Height of the table plane in the base frame (m). Default: first ball centre - radius")
    # [NEW 23/11/2026] grasp height from the measured ball centre (ball on the table, in the hand, on another ball)
    parser.add_argument("--grasp-below-centre", type=float, default=0.013,
                        help="Grasp (design choice): TCP = fingertips closed this far below the ball centre (m), so "
                             "the fingers squeeze a bit under the equator; never lower than --tip-clearance above "
                             "the table. The camera error is NOT in here: see --camera-offset")
    parser.add_argument("--tip-clearance", type=float, default=0.02,
                        help="Height of the TCP (fingertips closed on the object) above the table at the grasp and at the release (m)")
    parser.add_argument("--drop", type=float, nargs=2, default=[0.45, -0.25], metavar=("X", "Y"),
                        help="Drop point on the table, base frame (m)")
    parser.add_argument("--drop-radius", type=float, default=0.06,
                        help="A ball closer than this to the drop point is delivered: it is not picked again (m)")

    # Repulsive fields (all forces are evaluated at the fingertips(average) and applied to the TCP site)
    parser.add_argument("--no-funnel", action="store_true",
                        help="Disable the funnel (attractor + table only, for comparison)")
    parser.add_argument("--carry-height", type=float, default=0.12, 
                        help="Funnel: height of the repulsive floor above the table, far from the goal (m)")
    parser.add_argument("--floor-speed", type=float, default=0.15, #0.15
                        help="Funnel: when the goal changes (object grasped / released) the floor restarts from the "
                             "height of the fingertips and rises at this speed, in m/s, instead of pushing with the "
                             "full force at once. 0 = floor always at carry height")
    parser.add_argument("--funnel-rho0", type=float, default=0.006, help="Funnel: radius of the free column (m)")
    parser.add_argument("--funnel-slope", type=float, default=2.5,
                        help="Funnel: slope of the wall (dz/drho). 2.5: mouth ~46 mm, no stall on the floor (lab 16/11)")
    parser.add_argument("--funnel-stiffness", type=float, default=1500.0, help="Funnel stiffness in N/m")
    parser.add_argument("--funnel-force", type=float, default=20.0,
                        help="Funnel force saturation in N (keep it above the attractor: max-force + soft-force)")
    parser.add_argument("--no-table", action="store_true", help="Disable the repulsion from the table plane")
    parser.add_argument("--table-d0", type=float, default=0.012,
                        help="Table: activation distance in m (keep it below --tip-clearance)")
    parser.add_argument("--table-stiffness", type=float, default=4000.0, help="Table stiffness in N/m")
    parser.add_argument("--table-force", type=float, default=15.0, help="Table force saturation in N")
    parser.add_argument("--field-damping", type=float, default=20.0,
                        help="Damping of funnel and table along their normal, in N*s/m")
    parser.add_argument("--camera-force", type=float, default=15.0,
                        help="Camera: peak repulsive force per point in N (0 = off)")
    parser.add_argument("--camera-sigma", type=float, default=0.10,
                        help="Camera: distance of the force peak in m (felt up to ~3 sigma). Simulation 16/11: with "
                             "0.15 the hand stalls 4 cm before a ball 57 cm from the camera (local minimum)")
    parser.add_argument("--camera-pos", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                        help="Camera centre in the base frame. Default: body zivid_camera of the scene")

    # Gripper
    parser.add_argument("--manual-gripper", action="store_true",
                        help="H5 never commands the gripper (close/open it from the terminal); it prints what it would do")
    parser.add_argument("--command-gripper", action="store_true",
                        help="Publish H5's opening to --gripper-cmd-topic (real gripper via gripper_node.py)")
    parser.add_argument("--gripper-cmd-topic", type=str, default="/hand/finger_distance",
                        help="Topic of H5's opening command (Float64, m); e.g. /prova/gripper for a dry run")
    parser.add_argument("--gripper-width-topic", type=str, default="/gripper/current_distance",
                        help="Real gripper: measured opening (Float64, m)")
    parser.add_argument("--gripper-object-topic", type=str, default="/gripper/object_detected",
                        help="Real gripper: object detected (Bool)")
    parser.add_argument("--grasp-width", type=float, default=0.10,
                        help="Opening with the hand empty, in m (0.10 -> ~96 mm real: margin for the camera error)")
    parser.add_argument("--release-width", type=float, default=0.11,
                        help="Opening commanded to release the object, in m (wider than --grasp-width: more room "
                             "around the ball when the hand leaves)")
    parser.add_argument("--close-width", type=float, default=0.001,
                        help="Command used to close, in m (0.001 = close fully, the force limit stops the fingers)")
    parser.add_argument("--close-tol", type=float, default=0.015,
                        help="Close when the fingertips are closer than this to the grasp point, in xy and in z (m)")
    parser.add_argument("--close-speed", type=float, default=0.02,
                        help="... and the TCP is slower than this (m/s)")
    parser.add_argument("--reopen-tol", type=float, default=0.03,
                        help="Hysteresis: reopen if the fingertips are pushed farther than this before the fingers close (m)")
    parser.add_argument("--min-object-width", type=float, default=0.03,
                        help="Fingers closed below this opening without an object = missed grasp (m)")
    parser.add_argument("--drop-tol", type=float, default=0.015,
                        help="Open when the fingertips are closer than this to the drop point and the TCP is slower "
                             "than --close-speed (m)")
    # Model fingers (PD with torque limit, see finger_torque). [NEW 17/11/2026] Used in BOTH cases:
    #   laptop simulation: they ARE the gripper (they follow H5's command; the torque limit = grasp force);
    #   real robot:        they only follow the measured opening of the real gripper (fingertip position in the
    #                      model); higher values (lab: 100 / 5) make them follow the real hand faster.
    parser.add_argument("--gripper-kp", type=float, default=200, help="Model fingers: position gain in N*m/rad")
    parser.add_argument("--gripper-torque", type=float, default=1.5,
                        help="Model fingers: torque limit in N*m (laptop: force limit of the simulated gripper)")

    # Orientation (same as H3/H4: fixed for the whole run)
    parser.add_argument("--target-yaw", type=float, default=0.0,
                        help="Rotation in deg of the target orientation about the vertical axis (0 = keep the initial one)")
    parser.add_argument("--target-rpy", type=float, nargs=3, default=None, metavar=("ROLL", "PITCH", "YAW"),
                        help="If given: FIXED gripper orientation in deg (see H3), e.g. 0 0 -45")
    parser.add_argument("--max-start-angle", type=float, default=60.0,
                        help="Safety: do not start if the target orientation is farther than this from the initial one (deg)")

    # EEc and tool geometry. Defaults = lab values (13/11)
    parser.add_argument("--offset", type=float, default=0.262,
                        help="[NEW 23/11/2026] Flange -> fingertips with the gripper CLOSED on the object, in m "
                             "(model with adapter: 0.262 at ~65 mm; open 0.244 = Desk TCP)")
    parser.add_argument("--arm-length", type=float, default=0.25, help="Distance in m of P1, P2 from the TCP")
    parser.add_argument("--p3-length", type=float, default=0.7, help="Distance in m of P3 above the TCP")
    parser.add_argument("--tool-yaw", type=float, default=90.0, help="Gripper rotation in deg about the flange z axis")
    parser.add_argument("--scene", type=str, default=None,
                        help="MuJoCo scene XML (use fr3_robotiq/scene_h5.xml; default: menagerie FR3, no gripper)")

    # Joint limit barriers (same as H3)
    parser.add_argument("--no-joint-limits", action="store_true")
    parser.add_argument("--joint-limit-tolerance", type=float, default=0.25)
    parser.add_argument("--joint-limit-torque", type=float, nargs=2, default=[20.0, 5.0], metavar=("BIG", "SMALL"))
    parser.add_argument("--joint-limit-damping", type=float, default=2.0)

    # ROS 2 (real robot)
    parser.add_argument("--update-state", action="store_true", help="Read the real robot joint state from ROS")
    parser.add_argument("--publish-torques", action="store_true", help="Publish computed joint torques to ROS")
    parser.add_argument("--sub-topic", type=str, default="/robot1/franka/joint_states",
                        help="Topic with the real robot JointState")
    parser.add_argument("--torque-pub-topic", type=str, default="/robot1/torque_subscriber_controller/external_torques",
                        help="Topic where torques are published (use /prova/coppie for a dry run)")
    parser.add_argument("--torque-mode", type=str, default="vmc", choices=["total", "vmc"])
    parser.add_argument("--pub-rate", type=float, default=0.0,
                        help="Torque publishing rate in Hz; 0 (default) = publish right after each control step")
    parser.add_argument("--reliable", action="store_true",
                        help="Use RELIABLE QoS for robot state/torques instead of the default BEST_EFFORT (depth 1)")

    args = parser.parse_args()
    if args.sim_ball is not None and (args.update_state or args.fixed_ball is not None):
        parser.error("--sim-ball is for pure simulation: do not use it with --update-state or --fixed-ball")

    # ------------------------------------------------------------------
    # Model: FR3 (+ Robotiq) + sites on fr3_link7 (TCP, P1, P2, P3) and wrist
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
    # [NEW 18/11/2026] "elbow" site on fr3_link4 removed (not used)
    spec.body("fr3_link6").add_site(name="wrist", pos=[0, 0, 0], size=[0.015, 0, 0], rgba=[1, 0.5, 0, 1])

    arm_joints = [f"fr3_joint{i}" for i in range(1, 8)]

    # Start configuration: the "home" keyframe of the scene. With the physical ball the model has 7 more
    # coordinates and the keyframe no longer fits: it is read, removed, and applied by hand to the arm.
    # (Real robot: this start pose is overwritten by the first /joint_states.)
    home_q = None
    try:
        key = spec.key("home")
        if key is not None:
            home_q = np.array(key.qpos, dtype=float)[:7]
            if args.sim_ball is not None:          # [LAPTOP SIM ONLY]
                spec.delete(key)
    except Exception:
        pass

    if args.sim_ball is not None:              # [LAPTOP SIM ONLY] physical ball with a free joint
        ball_body = spec.worldbody.add_body(name="sim_ball", pos=list(args.sim_ball))
        ball_body.add_freejoint()
        ball_body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[args.ball_radius, 0, 0], mass=0.058,
                           rgba=[0.8, 0.95, 0.2, 1], friction=[1.0, 0.01, 0.002], condim=6)   # rolling friction: it stops

    model = spec.compile()
    model.opt.timestep = args.timestep
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION
    if args.sim_ball is not None:              # [LAPTOP SIM ONLY] contact settings for the simulated grasp
        # Simulated grasp: with the default soft contacts the ball creeps out of the fingers in a few seconds
        model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        model.opt.impratio = 10.0

    # Gripper of the model: the "gripper_position" equality (no force limit) is switched off; the fingers are
    # driven by a position controller with a torque limit (see finger_torque below)
    try:
        grip_eq = model.equality("gripper_position").id
        model.eq_active0[grip_eq] = 0
        fj = model.joint("finger_joint")
        fj_q, fj_v = int(fj.qposadr[0]), int(fj.dofadr[0])
        has_gripper = True
    except KeyError:
        has_gripper = False
        print("Scene without the Robotiq: no gripper, fingertips = TCP site")

    data = mujoco.MjData(model)
    if home_q is not None:
        for name, q in zip(arm_joints, home_q):
            data.qpos[model.jnt_qposadr[model.joint(name).id]] = q
    mujoco.mj_forward(model, data)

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
    point_ids = [model.site(name).id for name in ("p1", "p2", "p3")]
    wrist_id = model.site("wrist").id
    eec_site = MuJoCoSite(eec_id, "EEc")

    # Degrees of freedom of the robot (arm + gripper): the model robot is gravity compensated, the ball is not
    robot_dofs = np.ones(model.nv, dtype=bool)
    sim_ball_id = None                         # [LAPTOP SIM ONLY] body of the physical ball (None on the real robot)
    if args.sim_ball is not None:              # [LAPTOP SIM ONLY] the ball must fall: exclude it from the compensation
        sim_ball_id = model.body("sim_ball").id
        adr = int(model.jnt_dofadr[model.body_jntadr[sim_ball_id]])
        robot_dofs[adr:adr + 6] = False

    # [NEW 23/11/2026] Fingertips = TCP site (fingertips with the gripper CLOSED on the object, --offset).
    # The pad-tip computation from the model fingers and the start-up check were removed.
    print(f"TCP = fingertips closed on the object: {FLANGE_Z + args.offset:.4f} m from fr3_link7 "
          f"(--offset {args.offset:.4f} from the flange)")

    def fingertips():
        """TCP site in the base frame (= fingertips with the gripper closed on the object)."""
        return data.site_xpos[eec_id].copy()

    # ------------------------------------------------------------------
    # Attractor: 3 pairs P_i <-> Q_i (same as H3/H4)
    # ------------------------------------------------------------------
    k_pair, d_pair, f_pair = args.stiffness / N_PAIRS, args.damping / N_PAIRS, args.max_force / N_PAIRS
    targets, connections = [], []
    for i, sid in enumerate(point_ids, start=1):
        target = StaticObject(ObjectState(np.zeros(3), linear_velocity=np.zeros(3)), name=f"Q{i}")
        targets.append(target)
        connections.append(VirtualConnection(
            source=MuJoCoSite(sid, f"P{i}"), target=target,
            components=(
                [TanhSpring(stiffness=k_pair, max_force=f_pair)]
                # soft spring in parallel (low stiffness, higher force)
                + [TanhSpring(stiffness=args.soft_stiffness / N_PAIRS, max_force=args.soft_force / N_PAIRS)]
                + [LinearDamper(damping=d_pair)]),
            name=f"P{i}_to_Q{i}"))
    attractor_force = args.max_force + args.soft_force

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

    
    # ------------------------------------------------------------------
    # ROS interface: ALL topics of H5 in one place
    #   robot  sub  joint_states          (library, via RobotROSBridge)   --update-state
    #   robot  pub  external_torques      (library, via RobotROSBridge)   --publish-torques
    #   camera sub  /h4/ball_pose         (here)                          no --fixed-ball / --sim-ball
    #   hand   pub  /hand/finger_distance (here)                          --command-gripper
    #   hand   sub  current_distance      (here)                          --update-state
    #   hand   sub  object_detected       (here)                          --update-state
    # ------------------------------------------------------------------
    ball_target = BallTarget(args.confirm_tol, args.workspace)
    use_camera = args.fixed_ball is None and args.sim_ball is None
    use_robot_ros = args.update_state or args.publish_torques
    use_gripper_ros = has_gripper and (args.update_state or args.command_gripper)
    bridge = None
    #--------------------------------CAMERA---------------------------------
    if use_camera or use_robot_ros or use_gripper_ros:
        from mujoco_vmc import RobotROSBridge, RobotStateSynchronizer   # imports rclpy: only when ROS is used, synchornized the 7 joints with the corresponded index in the model
        synchronizer = RobotStateSynchronizer(model)
        # The bridge also creates the ROS node used for the other subscriptions (it spins in a background thread)
        bridge = RobotROSBridge(
            synchronizer=synchronizer,
            sub_topic=args.sub_topic if args.update_state else None,
            pub_torque_topic=args.torque_pub_topic if args.publish_torques else None,
            pub_rate_hz=args.pub_rate,
            node_name="h5_vmc",
            reliable=args.reliable,
        )
        bridge.start()

    if use_camera:
        from geometry_msgs.msg import PoseStamped   # SUbscriber PoseStamped on /h4/ball_pose
        #Ball call back-> message from the real camera->return position of ball's centre 
        def _ball_cb(msg):          #the call back calls ball_target.update_ball() and take the position only, no orientation
            p = msg.pose.position          # orientation (identity) ignored
            # [NEW 23/11/2026] TEMPORARY PATCH: remove the camera calibration error (--camera-offset), real camera only
            ball_target.update_ball(np.array([p.x, p.y, p.z]) - np.asarray(args.camera_offset))

        ball_sub = bridge.node.create_subscription(PoseStamped, args.ball_topic, _ball_cb, 1)
        print(f"Listening for the ball on {args.ball_topic}")
        if np.any(np.asarray(args.camera_offset) != 0.0):
            print(f"TEMPORARY PATCH: camera offset {np.round(1000 * np.asarray(args.camera_offset), 1)} mm subtracted "
                  "from every ball (--camera-offset 0 0 0 to disable)")
    else:
        # [LAPTOP SIM ONLY with --sim-ball] / no camera with --fixed-ball
        # fixed or simulated ball: give it twice so it is "confirmed"
        for _ in range(2):
            ball_target.update_ball(args.sim_ball if args.sim_ball is not None else args.fixed_ball)
        print("Simulated ball + fake camera" if args.sim_ball is not None else f"Fixed ball: {args.fixed_ball}")
    #------------------------------------------------------------------------------------

    #--------------------REAL GRIPPER------------------------------------------------------
    # Real gripper: command out (only with --command-gripper), measured opening and object detection in
    gripper_lock = threading.Lock()
    gripper_meas = {"width": None, "object_detected": False}      # written by the ROS callbacks ([NEW 17/11/2026] names as the parser)
    gripper_cmd_pub = None
    if use_gripper_ros:
        from std_msgs.msg import Bool, Float64

        if args.command_gripper and not args.manual_gripper:
            gripper_cmd_pub = bridge.node.create_publisher(Float64, args.gripper_cmd_topic, 10)
            print(f"Gripper command published on {args.gripper_cmd_topic}")

        if args.update_state:
            def _gripper_width_cb(msg):
                if np.isfinite(msg.data):
                    with gripper_lock:
                        gripper_meas["width"] = float(msg.data)

            def _gripper_object_cb(msg):
                with gripper_lock:
                    gripper_meas["object_detected"] = bool(msg.data)

            gripper_width_sub = bridge.node.create_subscription(Float64, args.gripper_width_topic, _gripper_width_cb, 1)
            gripper_object_sub = bridge.node.create_subscription(Bool, args.gripper_object_topic, _gripper_object_cb, 1)
            print(f"Real gripper state from {args.gripper_width_topic} and {args.gripper_object_topic}")
#------------------------------------------------------------------------------------
#-------------------------SAFETY WAITING TIME------------------------------------------------
    def stop(msg):
        print(msg)
        if bridge is not None:
            bridge.stop()

    # SAFETY: wait for the first real robot state (same as H3 5s)
    if args.update_state:
        t0 = time.perf_counter()
        while not bridge.apply_incoming_state(data):
            if time.perf_counter() - t0 > 5.0: 
                return stop(f"No robot state received on {args.sub_topic} within 5 s: stopping.")
            time.sleep(0.01)
        print(f"Received robot state. Real TCP position: {np.round(data.site_xpos[eec_id], 4)}")

    # SAFETY: wait for the first valid (confirmed, inside the workspace) ball (from wait-target seconds)
    t0 = time.perf_counter()
    ball, _ = ball_target.get_ball()
    while ball is None:
        if time.perf_counter() - t0 > args.wait_target:
            return stop(f"No valid ball on {args.ball_topic} within {args.wait_target} s "
                        f"(rejected: {ball_target.n_rejected}): stopping.")
        time.sleep(0.05)
        ball, _ = ball_target.get_ball()
    if args.update_state:
        bridge.apply_incoming_state(data)      # the robot may have been moved while waiting for the ball

    table_z = args.table_z if args.table_z is not None else float(ball[2] - args.ball_radius)
    tip_z = table_z + args.tip_clearance                     # height of the fingertips at grasp and release
    drop_tip = np.array([args.drop[0], args.drop[1], tip_z])
    home_tip = fingertips()                                  # start pose = "home"
    print(f"Ball: {np.round(ball, 4)} | table plane z = {table_z:.4f} m"
          f"{'' if args.table_z is not None else ' (ball centre - radius)'} | fingertips at grasp z = {tip_z:.4f} m")
    print(f"Drop point: {np.round(drop_tip, 3)} | home (fingertips at start): {np.round(home_tip, 3)}")

    R_desired = desired_orientation()
    angle0 = np.degrees(rotation_angle(data.site_xmat[eec_id].reshape(3, 3), R_desired))
    print(f"Initial orientation error: {angle0:.1f} deg")
    if angle0 > args.max_start_angle:
        return stop(f"Target orientation too far ({angle0:.1f} deg > {args.max_start_angle:.1f} deg): stopping.")

    # ------------------------------------------------------------------
    # Repulsive fields
    # ------------------------------------------------------------------
    goal_anchor = StaticObject(ObjectState(home_tip.copy(), linear_velocity=np.zeros(3)), name="fingertip_goal")
    table_anchor = StaticObject(ObjectState(np.array([0.0, 0.0, table_z]), linear_velocity=np.zeros(3)), name="table")
    up = np.array([0.0, 0.0, 1.0])
    funnel = table = None
    if not args.no_funnel:
        funnel = FunnelRepulsion(z_cap=table_z + args.carry_height,
                                  rho0=args.funnel_rho0, 
                                  slope=args.funnel_slope,
                                 stiffness=args.funnel_stiffness, 
                                 max_force=args.funnel_force,
                                 damping=args.field_damping)
        
        connections.append(VirtualConnection(source=eec_site, 
                                             target=goal_anchor, 
                                             components=[funnel], 
                                             name="funnel"))
        
        if args.funnel_force <= attractor_force:
            print(f"WARNING: --funnel-force is not above the attractor force ({attractor_force:.1f} N): "
                  "the attractor can push through the funnel")
    if not args.no_table:
        table = PlaneRepulsion(up, stiffness=args.table_stiffness, d0=args.table_d0, max_force=args.table_force,
                               damping=args.field_damping)
        connections.append(VirtualConnection(source=eec_site, target=table_anchor, components=[table], name="table"))
        if args.table_d0 >= args.tip_clearance:
            print("WARNING: --table-d0 is not below --tip-clearance: the table field is active at the grasp height")

    camera_pos = None
    if args.camera_force > 0.0:
        if args.camera_pos is not None:
            camera_pos = np.array(args.camera_pos, dtype=float)
        else:
            try:
                cam = model.body("zivid_camera").id          # housing centre: 8 cm behind the optical origin
                camera_pos = data.xpos[cam] + data.xmat[cam].reshape(3, 3) @ np.array([0.0, 0.0, -0.08])
            except KeyError:
                print("No zivid_camera body in the scene and no --camera-pos: camera repulsion OFF")
        if camera_pos is not None:
            camera_anchor = StaticObject(ObjectState(camera_pos, linear_velocity=np.zeros(3)), name="camera")
            # [NEW 17/11/2026] elbow removed: only TCP and wrist are repelled by the camera
            for sid, name in ((eec_id, "EEc"), (wrist_id, "wrist")):
                connections.append(VirtualConnection(
                    source=MuJoCoSite(sid, name), target=camera_anchor,
                    components=[camera_repulsion(args.camera_force, args.camera_sigma)], name=f"camera_{name}"))
            print(f"Camera repulsion ON: centre {np.round(camera_pos, 3)}, peak {args.camera_force} N at "
                  f"{args.camera_sigma} m | distance from the ball: {np.linalg.norm(camera_pos - ball):.2f} m")

    # [NEW 17/11/2026] elbow plane removed (never used; tests with 5 start poses: elbow always > 30 cm above
    # the table).

    mechanism = VirtualMechanism(connections=connections)

    # [NEW 16/11/2026] Repulsive fields shown in the viewer and in the status line
    FIELD_COLORS = {"funnel": [0.2, 0.5, 1.0, 1.0], "table": [1.0, 0.6, 0.0, 1.0],
                    "camera": [1.0, 0.0, 0.0, 1.0]}
    FORCE_SCALE = 0.01                 # arrow length in the viewer: 1 cm per N
    field_connections = [c for c in connections if c.name.split("_")[0] in FIELD_COLORS]

    def field_forces():
        """[(kind, point of application shown, force)] of every repulsive field, evaluated on the current state."""
        out = []
        for c in field_connections:
            kind = c.name.split("_")[0]
            force = np.asarray(c.compute_world_force(model, data), dtype=float)[:3]
            point = fingertips() if kind in ("funnel", "table") else data.site_xpos[c.source.site_id].copy()
            out.append((kind, point, force))
        return out

    # ------------------------------------------------------------------
    # State of the policy: only latches (hysteresis) and time stamps of events. No "phase" variable.
    # ------------------------------------------------------------------
    current_goal = home_tip.copy()
    print(f"Attractor: double spring, Q_i fixed on the goal | stiff {args.stiffness:.0f} N/m up to {args.max_force} N"
          f" + soft {args.soft_stiffness:.0f} N/m up to {args.soft_force} N (totals) | damping {args.damping}")
    max_rot = 0.0                      # largest orientation error of the run [deg], printed at the end
    nominal_floor_z = table_z + args.carry_height    # nominal height of the funnel floor
    virtual_floor_z = nominal_floor_z                # current height of the floor (it restarts lower when the goal changes)
    floor_goal_kind = "home"                # goal the floor was last raised for

    current_goal_kind = "home"
    closing = False                    # latch: close command given, waiting for the object
    releasing = False                  # latch: open command given at the drop point
    t_ball_reset = -np.inf             # balls accepted before this time are not used (after a release or a missed
                                       # grasp): wait for a NEW camera measurement. -inf at start: every ball is valid
    t_close_start = -np.inf            # [NEW 23/11/2026] time of the last close command: on a missed grasp only the
                                       # balls accepted BEFORE it are dropped (those seen while closing stay valid)
    gripper_cmd = args.grasp_width if has_gripper else None
    gripper_cmd_sent = None                   # last command published / printed
    holding = False
    gripper_width = GRIP_MAX_WIDTH
    # [LAPTOP SIM ONLY] the next three variables: on the real robot "holding" comes from /gripper/object_detected
    t_moving = time.perf_counter()     # last time the model fingers were moving
    sim_object = False                 # fingers stopped on an object (kept while they stay closed on it) = simulated object_detected
    next_sim_capture = 0.0             # time of the next capture of the fake camera

    def measure_gripper(now):
        """(opening [m], holding) from the real gripper, or from the model fingers in simulation."""
        nonlocal t_moving, sim_object
        if not has_gripper:
            return GRIP_MAX_WIDTH, False
        if args.update_state:                  # REAL ROBOT: values written by _gripper_width_cb / _gripper_object_cb, then return
            with gripper_lock:
                w, obj = gripper_meas["width"], gripper_meas["object_detected"]
            return (q_to_width(data.qpos[fj_q]) if w is None else w), obj
        
        # [LAPTOP SIM ONLY] from here to the end of the function: object detection imitated from the model fingers
        w = q_to_width(data.qpos[fj_q])
        if abs(data.qvel[fj_v]) > 0.05:
            t_moving = now
        commanded_closed = gripper_cmd is not None and gripper_cmd <= args.close_width + 1e-9
        if not commanded_closed or w < args.min_object_width:
            sim_object = False                     # opened, or closed on nothing
        elif now - t_moving > 0.3:
            sim_object = True                      # stopped before closing completely: something is in between
        return w, sim_object

    def finger_torque():
        """Model fingers: PD position control with a torque limit (the simulated force limit of the gripper).
        Simulation: they follow H5's command. Real robot: they follow the measured opening (display + fingertips)."""
        target = gripper_width if args.update_state else gripper_cmd   # real: measured opening | laptop: H5's command
        q_des = width_to_q(target)
        tau = args.gripper_kp * (q_des - data.qpos[fj_q]) - 0.5 * data.qvel[fj_v]
        return float(np.clip(tau, -args.gripper_torque, args.gripper_torque))

    def step_iteration():
        """Measurements -> fingertip goal + gripper command -> fields -> VMC torques -> publish -> mj_step."""
        nonlocal current_goal, current_goal_kind, closing, releasing, t_ball_reset, t_close_start, max_rot, floor_goal_kind, virtual_floor_z
        nonlocal gripper_cmd, gripper_cmd_sent, holding, gripper_width, next_sim_capture, t_moving
        if args.update_state:
            bridge.apply_incoming_state(data)
        now = time.perf_counter()

        # [LAPTOP SIM ONLY] Fake camera: true ball position, unless the hand covers it
        if sim_ball_id is not None and data.time >= next_sim_capture:
            next_sim_capture = data.time + args.sim_cam_period
            p_ball = data.xpos[sim_ball_id]
            covered = (np.linalg.norm((data.site_xpos[eec_id] - p_ball)[:2]) < args.sim_occlusion
                       and data.site_xpos[eec_id][2] - p_ball[2] < 0.25)     # hand low above the ball
            if not covered:
                ball_target.update_ball(p_ball)

        # ---------------- measurements ----------------
        tip = fingertips()                          # = TCP site
        tcp_speed = float(np.linalg.norm(eec_site.state(model, data).linear_velocity))
        gripper_width, holding = measure_gripper(now)
        ball, t_last_ball_accepted = ball_target.get_ball()

        # ---------------- fingertip goal: HOME|PICK|DROP ----------------
        ball_valid = ball is not None and t_last_ball_accepted > t_ball_reset
        delivered = ball_valid and np.linalg.norm(ball[:2] - drop_tip[:2]) < args.drop_radius
        if holding or releasing:               # releasing: stay at the drop point until the fingers are open
            current_goal, current_goal_kind = drop_tip, "drop"
        elif ball_valid and not delivered:
            grasp_z = max(ball[2] - args.grasp_below_centre, tip_z)    # [NEW 23/11/2026] z from the camera, table as lower limit
            current_goal, current_goal_kind = np.array([ball[0], ball[1], grasp_z]), "pick"
        else:
            current_goal, current_goal_kind = home_tip, "home"

        # [NEW 18/11/2026] Approach only with the hand open: goal "pick" but fingers not open yet (start with the
        # hand closed, open command lost) -> the goal stays at carry height, the fingertips do not go down.
        # Not while closing (the fingers are closing on the ball on purpose).
        hand_not_open = (current_goal_kind == "pick" and has_gripper and not closing
                         and gripper_width < args.grasp_width - 0.01)
        if hand_not_open:
            current_goal = np.array([current_goal[0], current_goal[1], max(current_goal[2], nominal_floor_z)])

        # [NEW 16/11/2026] Rising floor: no step of force when the funnel jumps to a new goal
        if funnel is not None and args.floor_speed > 0.0:  # if =0 step force is implemented
            if current_goal_kind != floor_goal_kind:
                floor_goal_kind = current_goal_kind
                virtual_floor_z = min(nominal_floor_z, float(tip[2]))                # restart from the fingertips
            virtual_floor_z = min(nominal_floor_z, virtual_floor_z + args.floor_speed * model.opt.timestep)
            funnel.z_cap = virtual_floor_z

        max_rot = max(max_rot, np.rad2deg(rotation_angle(data.site_xmat[eec_id].reshape(3, 3), R_desired)))

        # ---------------- REAL gripper command ----------------
        if has_gripper:
            err = tip - current_goal
            e_xy, e_z = float(np.linalg.norm(err[:2])), abs(float(err[2]))
            if holding:
                if (current_goal_kind == "drop" and e_xy < args.drop_tol and e_z < args.drop_tol
                        and tcp_speed < args.close_speed):          # [NEW 16/11/2026] release only when still
                    releasing = True
                gripper_cmd = args.release_width if releasing else args.close_width
            elif releasing:                         # open command given: wait for the fingers to open
                gripper_cmd = args.release_width
                if gripper_width > args.release_width - 0.01:
                    releasing = closing = False
                    t_ball_reset = now                 # use the ball again only after a new measurement
            elif closing:                           # close command given: wait for the object
                gripper_cmd = args.close_width
                if gripper_width < args.min_object_width:          # closed on nothing: missed grasp
                    closing = False
                    t_ball_reset = t_close_start       # [NEW 23/11/2026] missed grasp: drop only the balls accepted
                                                       # before the close command; a ball seen while closing (moved)
                                                       # stays valid and the goal keeps following it
                elif e_xy > args.reopen_tol and gripper_width > args.grasp_width - 0.01:
                    closing = False                             # pushed away before the fingers started to close
            elif (current_goal_kind == "pick" and not hand_not_open      # [NEW 18/11/2026] not at the raised goal
                  and e_xy < args.close_tol and e_z < args.close_tol
                  and tcp_speed < args.close_speed):
                closing = True
                t_close_start = now                # [NEW 23/11/2026]
                gripper_cmd = args.close_width
            else:
                gripper_cmd = args.grasp_width

            if gripper_cmd != gripper_cmd_sent:               # only when it changes (gripper_node.py drops close commands)
                t_moving = now                      # [LAPTOP SIM ONLY] the "fingers stopped" timer restarts
                if args.manual_gripper:
                    print(f"[gripper] manual mode: H5 would command {1000 * gripper_cmd:.0f} mm")
                else:
                    print(f"[gripper] command {1000 * gripper_cmd:.0f} mm ({current_goal_kind}, holding {holding})")
                    if gripper_cmd_pub is not None:
                        gripper_cmd_pub.publish(Float64(data=float(gripper_cmd)))
                gripper_cmd_sent = gripper_cmd

        # ---------------- virtual mechanism ----------------
        update_targets(current_goal, R_desired)     # attractor: Q_i fixed on the goal ([NEW 23/11/2026] goal = TCP)
        goal_anchor.set_state(ObjectState(current_goal.copy(), linear_velocity=np.zeros(3)))          # axis of the funnel
        

        data.qfrc_applied[:] = 0.0
        mechanism.apply(model, data)
        if limits is not None:
            limits.apply(model, data)

        if args.publish_torques:
            tau = data.qfrc_applied[synchronizer.qvel_indices].copy()
            if args.torque_mode == "total":
                tau += data.qfrc_bias[synchronizer.qvel_indices]
            bridge.publish(data, torques=tau)

        # Model only (nothing here is sent to the robot): fingers, gravity/Coriolis compensation of the robot
        # (not of the ball), physics step.
        #   laptop simulation: this step IS the motion of the robot, of the fingers and of the ball;
        #   real robot: the arm joints are overwritten by the next /joint_states, so the step only moves the
        #               model fingers (towards the measured opening).
        if has_gripper:
            data.qfrc_applied[fj_v] += finger_torque()
        data.qfrc_applied[robot_dofs] += data.qfrc_bias[robot_dofs]
        mujoco.mj_step(model, data)

    def status(): 
        """Return the status line (printed by run_loop every --print-period, with time and max gap):
        goal kind | fingertips -> goal error (xy norm, signed z) | fingertip height above the table |
        orientation error | age of the last accepted ball (OLD after --target-timeout) |
        gripper command, measured opening, holding | current force of each repulsive field
    (   camera: largest of its points) | joint closest to its limit and its margin."""
        
        tip = fingertips()
        err = tip - current_goal
        _, t_last_ball_accepted = ball_target.get_ball()
        age = time.perf_counter() - t_last_ball_accepted if t_last_ball_accepted is not None else np.inf
        rot_err = np.rad2deg(rotation_angle(data.site_xmat[eec_id].reshape(3, 3), R_desired))
        q = data.qpos[arm_qpos]
        margins = np.minimum(q - arm_range[:, 0], arm_range[:, 1] - q)
        j = int(np.argmin(margins))
        age_txt = "fixed" if args.fixed_ball is not None else f"{age:4.1f} s" + (" OLD" if age > args.target_timeout else "")
        grip_txt = ""
        if has_gripper:
            grip_txt = (f" | grip cmd {1000 * gripper_cmd:3.0f} meas {1000 * gripper_width:5.1f} mm"
                        f" hold {int(holding)}")
        # [NEW 16/11/2026] force of each repulsive field in N (camera: the largest of its two points)
        f_max = {}
        for kind, _, force in field_forces():
            f_max[kind] = max(f_max.get(kind, 0.0), float(np.linalg.norm(force)))
        field_txt = " | F " + " ".join(f"{kind} {f:4.1f}" for kind, f in f_max.items()) + " N" if f_max else ""
        return (f"{current_goal_kind:4s} | tip->goal xy {1000 * np.linalg.norm(err[:2]):6.1f} z {1000 * err[2]:+7.1f} mm"
                f" | tip z-table {1000 * (tip[2] - table_z):6.1f} mm | rot {rot_err:5.2f} deg"
                f" | ball age {age_txt}{grip_txt}{field_txt} | limit q{j + 1} {margins[j]:.2f} rad")

    def draw(scene):
        """Viewer: measured ball (white), goal (blue), fingertips (green), drop (magenta), Q_i, springs,
        funnel shape (light blue lines) and repulsive forces (arrows: funnel light blue, table orange, camera red)."""
        b, _ = ball_target.get_ball()
        if b is not None:
            draw_sphere(scene, b, 0.02, [1.0, 1.0, 1.0, 0.8])
        draw_sphere(scene, current_goal, 0.012, [0.0, 0.3, 1.0, 0.9])                          # goal + axis of the funnel
        draw_segment(scene, current_goal, current_goal + np.array([0.0, 0.0, args.carry_height]), 0.002, [0.0, 0.3, 1.0, 0.6])
        draw_sphere(scene, fingertips(), 0.008, [0.0, 1.0, 0.0, 1.0])
        draw_sphere(scene, drop_tip, 0.012, [1.0, 0.0, 1.0, 0.8])

        # [NEW 16/11/2026] shape of the funnel: ring of the free column at the goal height, ring where the wall
        # reaches the floor (carry height), and the wall between them
        if funnel is not None and current_goal[2] < funnel.z_cap:
            r_cap = funnel.rho0 + (funnel.z_cap - current_goal[2]) / funnel.slope
            angles = np.linspace(0.0, 2.0 * np.pi, 13)
            low = [current_goal + np.array([funnel.rho0 * np.cos(a), funnel.rho0 * np.sin(a), 0.0]) for a in angles]
            top = [np.array([current_goal[0] + r_cap * np.cos(a), current_goal[1] + r_cap * np.sin(a), funnel.z_cap]) for a in angles]
            for i in range(12):
                draw_segment(scene, low[i], low[i + 1], 0.0015, [0.2, 0.5, 1.0, 0.7])
                draw_segment(scene, top[i], top[i + 1], 0.0015, [0.2, 0.5, 1.0, 0.7])
                if i % 2 == 0:
                    draw_segment(scene, low[i], top[i], 0.001, [0.2, 0.5, 1.0, 0.4])

        # [NEW 16/11/2026] repulsive forces: arrow from the point where the field is evaluated, 1 cm per N,
        # drawn only while the field is pushing (> 0.2 N)
        for kind, point, force in field_forces():
            if np.linalg.norm(force) > 0.2:
                tip_arrow = point + FORCE_SCALE * force
                draw_segment(scene, point, tip_arrow, 0.004, FIELD_COLORS[kind])
                draw_sphere(scene, tip_arrow, 0.008, FIELD_COLORS[kind])
        if camera_pos is not None:
            draw_sphere(scene, camera_pos, args.camera_sigma, [1.0, 0.0, 0.0, 0.08])
            # [NEW 18/11/2026] camera springs: line point -> camera centre, only while pushing (> 0.2 N);
            # thicker and more opaque with the force (full at the peak --camera-force). Not Omar's draw_spring_damper:
            # its colour follows the stretch, which for a repulsive spring is the opposite of the force.
            for kind, point, force in field_forces():
                f = float(np.linalg.norm(force))
                if kind == "camera" and f > 0.2:
                    level = min(1.0, f / args.camera_force)
                    draw_segment(scene, point, camera_pos, 0.003 + 0.005 * level, [1.0, 0.0, 0.0, 0.4 + 0.6 * level])
        for sid in point_ids:
            draw_segment(scene, data.site_xpos[eec_id], data.site_xpos[sid], 0.004, [0.6, 0.6, 0.6, 0.9])
            draw_sphere(scene, data.site_xpos[sid], 0.015, [1.0, 0.0, 0.0, 1.0])
        for target, sid in zip(targets, point_ids):
            qpt = target.state(model, data).position
            draw_sphere(scene, qpt, 0.015, [1.0, 0.5, 0.0, 0.8])
            draw_segment(scene, data.site_xpos[sid], qpt, 0.003, [1.0, 1.0, 0.0, 0.8])

    # With the real robot: lockstep, one control step per received state (Omar's update e4a9206)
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
    print(f"Largest orientation error of the run: {max_rot:.1f} deg")
    if bridge is not None:
        bridge.stop()


if __name__ == "__main__":
    main()
