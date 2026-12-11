#!/usr/bin/env python3
"""VMC NODE (node architecture, card 20): nodes/vmc_node.py, [NEW 25/11/2026] renamed from nodes/H5_nodes.py (step 7).
The vmc: lockstep loop at 1 kHz, H5's virtual mechanism (double spring, funnel, table, camera bubble), /target in,
/vmc/tcp and /vmc/home out; in simulation also /clock and the fake camera and gripper. Born from
H5_grasp_double_spring.py, whose decision logic was split into the nodes pgoal / pwhere / pgripper:
  step 1b-i : same logic as H5 (regression: identical).
  step 1b-ii: RULES OF THE CONTRACT in the orchestrators (decisions 9, 10, 11, 17 of card 20): pwhere decides only on
              the stable gripper states, "delivered" balls discarded in pgoal, pgripper does not read the hand;
              inputs /perception/balls + /gripper/state (legacy topics with --legacy-topics, decision 19);
              data.time in simulation (decision 20). H5's virtual mechanism UNCHANGED (decision 16).
  step 5    : pgripper EXTRACTED: ROS node nodes/pgripper_node.py (class in nodes/pgripper.py, its only copy). This
              process publishes /target (vmc_msgs/Target, on change) and /vmc/tcp (nav_msgs/Odometry, every
              --tcp-every steps) and NO LONGER commands the hand; the simulated gripper follows /hand/finger_distance.
              ROS + vmc_msgs needed also in simulation. Reference of the single process: tag nodi-1b-ii.
  step 6    : pgoal and pwhere EXTRACTED too (nodes/orchestrators_node.py = pgoal + pwhere + pgripper, classes in
              nodes/pgoal.py, nodes/pwhere.py, nodes/pgripper.py). This file is now the vmc only: it receives /target
              (latched: it keeps the last one if the orchestrators stop), publishes /vmc/tcp and /vmc/home (start pose
              = HOME and fixed orientation), in SIMULATION also /clock (= data.time: orchestrators with
              use_sim_time:=true) and, as fake devices, /perception/balls and /gripper/state (also with --fixed-ball
              and --legacy-topics, converting the old topics). On the robot every stamp is on the ROS system clock.
  Expected differences from H5: a ball moved while the fingers close -> the hand reopens as soon as the target
  leaves the hysteresis (--reopen-tol), instead of closing until the missed grasp; missed grasp -> HOME until the
  hand is OPEN, then BALL again if there is a new measurement.

H5 DOUBLE SPRING (pick & place of the ball with FIELDS): grasp, carry and release.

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

Gripper ([NEW 26/11/2026] since step 5 NOT commanded here: pgripper sends /hand/finger_distance, see
nodes/pgripper.py): BALL -> --grasp-width (0.10 m), closed when the TCP is at the grasp point and still; DROP ->
opened at the drop point; HOME -> open. The gripper STATE (OPEN, MOVING, HOLDING, CLOSED_EMPTY, FAULT) is decided
by the driver nodes/gripper_node.py and published on /gripper/state; in simulation (and with --legacy-topics) it is
imitated here by FakeGripper (same table). The vmc reads only width and width_cmd (Mechanism, decision 16); which
ball is valid after a release or a missed grasp is decided by pgoal / pwhere (decision 17).

Fingertips: [NEW 23/11/2026] the TCP site (--offset, 0.262 m) is the fingertip position with the gripper CLOSED
on the object (model with adapter: 0.244 open, 0.255 at 100 mm, 0.262 at ~65 mm, 0.268 closed). Goal, fields and
attractor all use the TCP: with the hand open the real fingertips are ~8 mm ABOVE it (safe side for the table),
and the arm does not move while the fingers close around the grasp point. The model fingers only follow the real
gripper for the viewer.

[[NEW 18/11/2026] Commands that worked (explicit values).

Lab, PC GPU, repo root, venv vmc + ROS environment; camera and gripper nodes already running.
Lab test 16/11 (5 automatic cycles in a row). ROBOT MOVES: Omar present, stop in hand.
(Dry run: add --torque-pub-topic /prova/coppie)
  python3 examples/thesis/nodes/vmc_node.py --update-state --publish-torques --scene examples/thesis/fr3_robotiq/scene_h5.xml --table-z 0.0156 --drop 0.57 -0.23 --grasp-width 0.10 --gripper-kp 100 --gripper-torque 5 --stiffness 1500 --max-force 2 --soft-stiffness 150 --soft-force 9 --damping 40 --funnel-force 20 --funnel-slope 2.5 --table-force 15 --tip-clearance 0.02 --table-d0 0.012
  + nodes/orchestrators_node.py --confirm-tol 0 (pgoal, pwhere, pgripper; --close-tol/--drop-tol 0.015 defaults),
  camera and gripper driver (nodes/COMANDI_nodi.md section 3b).

Laptop simulation, from examples/thesis/ (ball centre on the table = 0.0156 + 0.033 = 0.0486).
[NEW 25/11/2026] step 6: ROS + vmc_msgs sourced, ROS_LOCALHOST_ONLY=1, and in another terminal
  python3 nodes/orchestrators_node.py --ros-args -p use_sim_time:=true      (nodes/COMANDI_nodi.md section 3)
High gains: SIMULATION ONLY, not for the robot.
  python3 nodes/vmc_node.py --scene fr3_robotiq/scene_h5.xml --sim-ball 0.627 0.085 0.0486 --drop 0.57 -0.23 --table-z 0.0156 --stiffness 5000 --max-force 3 --soft-stiffness 300 --soft-force 15 --carry-height 0.20 --funnel-slope 4 --floor-speed 0.5 --funnel-force 40
Two uses of MuJoCo in this file, do not confuse them:
  - LAPTOP SIMULATION (no --update-state): MuJoCo IS the robot, the ball and the gripper. Everything is simulated.
  - REAL ROBOT (--update-state): MuJoCo is only the kinematic model of the real robot. At every step the 7 arm
    joints are overwritten with /joint_states; it is used to compute positions, Jacobians and the VMC torques,
    and for the viewer. The model fingers are NOT in /joint_states: they are moved by finger_torque() to
    follow the measured opening of the real gripper, so the fingertip position in the model stays right.
Lines and variables marked [LAPTOP SIM ONLY] are not used with the real robot.
"""

# Make the mujoco_vmc library importable without installing it (no pip install / venv on our PCs).
# [NEW 24/11/2026] File moved to examples/thesis/nodes/ (as camera_node.py): two folders on the path,
#   THESIS_DIR = examples/thesis  -> vmc_common, vmc_fields, nodes.interfaces
#   REPO_ROOT  = root of the repo -> mujoco_vmc
from pathlib import Path
import sys

_HERE = Path(__file__).resolve().parent
THESIS_DIR = _HERE.parent if _HERE.name == "nodes" else _HERE
REPO_ROOT = THESIS_DIR.parents[1]
for _p in (str(REPO_ROOT), str(THESIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import argparse
import threading
import time

import mujoco
import numpy as np

from vmc_common import draw_segment, draw_sphere, run_loop   # examples/thesis: real-time loop + viewer drawing
from vmc_fields import FunnelRepulsion, PlaneRepulsion, camera_repulsion   # examples/thesis
from nodes.interfaces import (DEFAULTS, FAST, KIND_NAMES, SLOW, STATE, STATE_NAMES, Ball, BallArray,   # [NEW 24/11/2026]
                              GripperState, Header, Pose, Target, TcpState,                   # messages, QoS,
                              ball_array_to_pose_array, gripper_state_from_array,             # formats and
                              gripper_state_to_array, pose_stamped_to_msg, qos, ros_now,      # ROS conversions
                              target_from_msg, tcp_state_to_odometry)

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

#------------------------------------------------------------------
# [NEW 24/11/2026, updated 26/11/2026] Node architecture (card 20). Since step 6 the deciders run in other processes
# (nodes/orchestrators_node.py) and talk to the vmc ONLY through the messages of nodes/interfaces.py:
#   pgoal      BallArray (every capture, also empty)       -> goal object (Ball)   nodes/pgoal.py
#   pwhere     goal object + GripperState                  -> Target                nodes/pwhere.py
#   pgripper   Target + TcpState                           -> opening [m]           nodes/pgripper.py
# Here, in the vmc: Mechanism (Target + GripperState width/width_cmd -> parameters of H5's virtual mechanism,
# decision 16) and, for the simulation / legacy topics only, FakeGripper.
# Times: data.time in the laptop simulation, the ROS system clock on the real robot (decision 20).
#------------------------------------------------------------------

class Mechanism:
    """vmc side: Target + gripper -> parameters of H5's virtual mechanism, UNCHANGED (decision 16); no forces here
    (computed at 1 kHz by VirtualMechanism.apply on the current pose). It reads from the gripper only the opening
    (width) and the last command (width_cmd), instead of H5's internal variables:
      closing        = GripperState.closing (last command = close)
      hand_not_open  = BALL, not closing, width < grasp_width - 10 mm -> goal raised to the carry height (wait above
                       the ball until the fingers are open, as H5)
    Attractor Q_i and funnel axis on that goal; rising floor (--floor-speed, decision 18) restarted from the TCP when
    the kind changes (its only memory)."""

    def __init__(self, update_targets, goal_anchor, funnel, floor_speed, nominal_floor_z, dt, grasp_width,
                 has_gripper, goal_tau=0.0):
        self.update_targets, self.goal_anchor, self.funnel = update_targets, goal_anchor, funnel
        self.floor_speed, self.nominal_floor_z, self.dt = floor_speed, nominal_floor_z, dt
        self.grasp_width, self.has_gripper = grasp_width, has_gripper
        self.floor_kind = Target.HOME          # target kind the floor was last raised for
        self.floor_z = nominal_floor_z         # current height of the floor
        self.goal = None                       # goal actually used (raised or not), for status and viewer
        self.goal_tau = goal_tau               # [NEW 26/11/2026] goal filter (--goal-tau), 0 = off
        self.goal_f = None                     # filtered goal (its only memory)

    def set_target(self, target: Target, hand: GripperState, tcp):
        goal = np.array(target.tcp.position)
        # [NEW 18/11/2026] Approach only with the hand open (not while closing: the fingers close on purpose)
        hand_not_open = (target.kind == Target.BALL and self.has_gripper and not hand.closing
                         and hand.width < self.grasp_width - 0.01)
        if hand_not_open:
            goal[2] = max(goal[2], self.nominal_floor_z)
        # [NEW 16/11/2026] Rising floor: no step of force when the funnel jumps to a new goal
        if self.funnel is not None and self.floor_speed > 0.0:
            if target.kind != self.floor_kind:
                self.floor_kind = target.kind
                self.floor_z = min(self.nominal_floor_z, float(tcp[2]))        # restart from the TCP
            self.floor_z = min(self.nominal_floor_z, self.floor_z + self.floor_speed * self.dt)
            self.funnel.z_cap = self.floor_z
        # [NEW 26/11/2026] GOAL FILTER (--goal-tau, 0 = off). It filters the POSITION where the springs are attached,
        # not the forces. Without it the goal jumps at every new measurement (camera at 5 Hz: a step every 0.2 s), and
        # with stiff springs every step is a jerk of the arm. With it, at every control step the goal used by the
        # springs moves only a small fraction of the way to the last measured goal:
        #     g_f <- g_f + (g - g_f) * dt / tau        (dt = model timestep, 1 ms; dt/tau = 0.5% with tau = 0.2 s)
        # No trajectory is planned and no point or spring is created: the same Q_i are moved a little at each step
        # (they were already set at each step, on a goal that jumped). A new measurement half way is simply followed.
        # Physical picture: a massless point tied to the measured goal by a spring k and slowed by a damper c,
        # tau = c / k; after a jump it covers 63% of it in tau, 95% in 3 tau. Applied to every goal change (ball moved,
        # ball -> drop -> home, goal raised by hand_not_open), same goal for the Q_i and the funnel axis. Like the
        # rising floor it counts control STEPS: with a loop slower than 1 kHz it is slower in real time.
        if self.goal_tau > 0.0:
            if self.goal_f is None:
                self.goal_f = goal.copy()                         # first target: taken as it is
            else:
                self.goal_f += (goal - self.goal_f) * min(1.0, self.dt / self.goal_tau)
            goal = self.goal_f.copy()
        self.update_targets(goal, target.tcp.rotation)    # attractor: Q_i fixed on the goal
        self.goal_anchor.set_state(ObjectState(goal, linear_velocity=np.zeros(3)))   # axis of the funnel
        self.goal = goal


class FakeGripper:
    """[LAPTOP SIM ONLY] the gripper driver imitated from the model fingers -> GripperState, same table as
    gripper_node.py (card 20). Fingers "still" = no finger speed for still_time s (of SIMULATED time) since the
    last motion or command.
        close command, still, width in (obj_min, obj_max) -> HOLDING   (gOBJ 2 in range)
        close command, still, otherwise                   -> CLOSED_EMPTY
        open command, still                               -> OPEN      (arrived, or stopped by something: gOBJ 1/3)
        otherwise                                         -> MOVING"""

    def __init__(self, obj_min, obj_max, still_time=0.3):
        self.obj_min, self.obj_max, self.still_time = obj_min, obj_max, still_time
        self.t_moving = -np.inf
        self.last_cmd = None

    def state(self, width, finger_speed, width_cmd, now) -> GripperState:
        if width_cmd != self.last_cmd or abs(finger_speed) > 0.05:
            self.last_cmd, self.t_moving = width_cmd, now
        if now - self.t_moving <= self.still_time:
            st = GripperState.MOVING
        elif width_cmd <= GripperState.CLOSE_CMD_MAX:
            st = GripperState.HOLDING if self.obj_min < width < self.obj_max else GripperState.CLOSED_EMPTY
        else:
            st = GripperState.OPEN
        return GripperState(Header(now), state=st, width=width, width_cmd=width_cmd)


def _ros_time(t):
    """[NEW 25/11/2026] float seconds -> builtin_interfaces/Time (for /clock in simulation)."""
    from builtin_interfaces.msg import Time
    sec = int(t)
    return Time(sec=sec, nanosec=min(int((t - sec) * 1e9), 999_999_999))


def main():
    parser = argparse.ArgumentParser(description="vmc node (ex H5): Franka FR3 + Robotiq, virtual mechanism of the pick & place")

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
    # [NEW 24/11/2026] decision 19: new topics by default, legacy topics only with --legacy-topics
    parser.add_argument("--balls-topic", type=str, default="/perception/balls",
                        help="[step 6] PUBLISHED here only by the fake devices (--sim-ball, --fixed-ball, --legacy-topics); "
                             "with the real camera nodes/camera_node.py publishes it and pgoal listens")
    parser.add_argument("--legacy-topics", action="store_true",
                        help="Use the OLD topics: ball from --ball-topic (PoseStamped, --camera-offset subtracted here) "
                             "and gripper opening from --gripper-width-topic (state imitated as in "
                             "simulation), CONVERTED here to --balls-topic and --gripper-state-topic for the "
                             "orchestrators. For H5's camera/driver nodes, before the new ones are tested")
    parser.add_argument("--ball-topic", dest="ball_topic", type=str, default="/h4/ball_pose",
                        help="LEGACY (--legacy-topics): ball centre topic (PoseStamped, fr3_link0, m)")
    # [NEW 23/11/2026] TEMPORARY PATCH for the camera calibration error (explicit, so it can be removed)
    parser.add_argument("--camera-offset", type=float, nargs=3, default=[0.0086, 0.0030, 0.0182],
                        metavar=("DX", "DY", "DZ"),
                        help="TEMPORARY PATCH, NOT A DESIGN PARAMETER: camera calibration error (m, base frame), "
                             "SUBTRACTED from every ball of the LEGACY topic --ball-topic (--legacy-topics only: "
                             "nodes/camera_node.py applies it itself on /perception/balls). "
                             "Default = camera - robot from the touch test of 16/11 at ONE point, mostly along "
                             "the optical axis (the camera sees the ball ~2 cm too close). Not applied to "
                             "--sim-ball / --fixed-ball. Set 0 0 0 after a new calibration; if the error changes "
                             "across the table, a constant offset is not enough: recalibrate.")

    # Task geometry
    parser.add_argument("--ball-radius", type=float, default=0.033, help="Ball radius in m")
    # [NEW 26/11/2026] shared parameters: default from nodes/interfaces.py DEFAULTS (one source for all the nodes)
    parser.add_argument("--table-z", type=float, default=DEFAULTS["table_z"],
                        help="Height of the table plane in the base frame (m), touch test 16/11 (shared: DEFAULTS)")
    # [NEW 23/11/2026] grasp height from the measured ball centre (ball on the table, in the hand, on another ball)
    parser.add_argument("--tip-clearance", type=float, default=DEFAULTS["tip_clearance"],
                        help="Height of the TCP (fingertips closed on the object) above the table at the grasp and at the release (m)")
    parser.add_argument("--drop", type=float, nargs=2, default=list(DEFAULTS["drop"]), metavar=("X", "Y"),
                        help="Drop point on the table, base frame (m) (shared: DEFAULTS)")
    # Repulsive fields (all forces are evaluated at the fingertips(average) and applied to the TCP site)
    parser.add_argument("--no-funnel", action="store_true",
                        help="Disable the funnel (attractor + table only, for comparison)")
    parser.add_argument("--carry-height", type=float, default=0.12, 
                        help="Funnel: height of the repulsive floor above the table, far from the goal (m)")
    parser.add_argument("--floor-speed", type=float, default=0.15, #0.15
                        help="Funnel: when the goal changes (object grasped / released) the floor restarts from the "
                             "height of the fingertips and rises at this speed, in m/s, instead of pushing with the "
                             "full force at once. 0 = floor always at carry height")
    parser.add_argument("--goal-tau", type=float, default=0.0,                     # [NEW 26/11/2026]
                        help="Goal filter time constant (s): the goal of the springs and of the funnel follows the "
                             "measured one as a first-order low-pass instead of jumping at each camera capture "
                             "(no jerks with stiff springs). 63%% of a jump in tau, 95%% in 3 tau. 0 = off (as before)")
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
    # [NEW 24/11/2026] step 5: the hand is commanded by nodes/pgripper_node.py (its parameters --close-tol,
    # --drop-tol, --close-speed, --reopen-tol, --release-width, --close-width are there, not here)
    parser.add_argument("--target-topic", type=str, default="/target",
                        help="[step 6] LISTENED: Target of pwhere (vmc_msgs/Target, QoS STATE, latched)")
    parser.add_argument("--home-topic", type=str, default="/vmc/home",
                        help="[step 6] Published once (latched): start pose of the TCP = HOME + fixed orientation")
    parser.add_argument("--clock-every", type=int, default=1,
                        help="[step 6, SIMULATION] publish /clock (= data.time) every this many steps")
    parser.add_argument("--sim-gripper-every", type=int, default=100,
                        help="[step 6] simulated / legacy gripper: publish /gripper/state every this many steps "
                             "(100 = 10 Hz, as the Modbus driver) and at every change of state")
    parser.add_argument("--tcp-topic", type=str, default="/vmc/tcp",
                        help="Published: TCP pose + velocity (nav_msgs/Odometry, QoS FAST)")
    parser.add_argument("--tcp-every", type=int, default=10,
                        help="Publish /vmc/tcp every this many control steps (10 at 1 kHz = 100 Hz)")
    parser.add_argument("--gripper-cmd-topic", type=str, default="/hand/finger_distance",
                        help="Listened: opening command of pgripper (Float64, m, QoS STATE): the SIMULATED gripper "
                             "and --legacy-topics follow it")
    parser.add_argument("--gripper-state-topic", type=str, default="/gripper/state",
                        help="Real gripper: GripperState (Float32MultiArray [state, width, width_cmd, current], "
                             "provisional) from nodes/gripper_node.py")
    parser.add_argument("--gripper-width-topic", type=str, default="/gripper/current_distance",
                        help="LEGACY (--legacy-topics): measured opening (Float64, m)")
    parser.add_argument("--grasp-width", type=float, default=DEFAULTS["grasp_width"],
                        help="Opening with the hand empty, in m (0.10 -> ~96 mm real: margin for the camera error)")
    parser.add_argument("--object-width-min", type=float, default=DEFAULTS["object_width_min"],
                        help="Gripper imitated (simulation, --legacy-topics): HOLDING only if the closed opening is "
                             "above this (m), as object_width_min of gripper_node.py")
    parser.add_argument("--object-width-max", type=float, default=DEFAULTS["object_width_max"],
                        help="... and below this (m), as object_width_max of gripper_node.py")
    # Model fingers (PD with torque limit, see finger_torque). [NEW 17/11/2026] Used in BOTH cases:
    #   laptop simulation: they ARE the gripper (they follow pgripper's command; the torque limit = grasp force);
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
    # ROS interface: ALL topics of the vmc in one place ([NEW 26/11/2026] updated to step 7)
    #   robot   sub joint_states            (library, RobotROSBridge)   --update-state (lockstep: one step per state)
    #   robot   pub external_torques        (library, RobotROSBridge)   --publish-torques
    #   nodes   sub /target                 (QoS STATE, latched)        always: the last one is kept
    #           pub /vmc/tcp                (QoS FAST)                  every --tcp-every steps
    #           pub /vmc/home               (QoS STATE)                 once, before the loop (start pose + orientation)
    #   hand    sub /hand/finger_distance   (QoS STATE)                 always: pgripper's command (model fingers, log)
    #           sub /gripper/state          (QoS SLOW)                  --update-state: real driver
    #   SIMULATION only (no --update-state):
    #           pub /clock                  (QoS FAST)                  = data.time, for use_sim_time:=true
    #   FAKE DEVICES (simulation, --fixed-ball, --legacy-topics):
    #           pub /perception/balls       (QoS SLOW)                  fake camera / conversion of /h4/ball_pose
    #           pub /gripper/state          (QoS SLOW)                  FakeGripper (legacy: from /gripper/current_distance)
    #   The real camera is NOT read here: nodes/camera_node.py -> /perception/balls -> pgoal.
    # [NEW 24/11/2026] Clock of all the stamps (decision 20): data.time in simulation, ROS system clock on the robot
    # ------------------------------------------------------------------
    def clock():
        # [NEW 25/11/2026] step 6: robot -> ROS system clock (same clock as the camera and the orchestrators)
        return ros_now(bridge.node) if args.update_state else data.time

    # ------------------------------------------------------------------
    use_camera = args.fixed_ball is None and args.sim_ball is None
    use_robot_ros = args.update_state or args.publish_torques
    bridge = None
    #--------------------------------CAMERA---------------------------------
    if True:            # [NEW 24/11/2026] step 5: ROS always (also in simulation: /target, /vmc/tcp, pgripper)
        from mujoco_vmc import RobotROSBridge, RobotStateSynchronizer   # imports rclpy: only when ROS is used, synchornized the 7 joints with the corresponded index in the model
        synchronizer = RobotStateSynchronizer(model)
        # The bridge also creates the ROS node used for the other subscriptions (it spins in a background thread)
        bridge = RobotROSBridge(
            synchronizer=synchronizer,
            sub_topic=args.sub_topic if args.update_state else None,
            pub_torque_topic=args.torque_pub_topic if args.publish_torques else None,
            pub_rate_hz=args.pub_rate,
            node_name="vmc",
            reliable=args.reliable,
        )
        bridge.start()

    # [NEW 25/11/2026] step 6: the vmc no longer listens to the camera (pgoal does). It PUBLISHES /perception/balls
    # only as a fake device: simulated / fixed ball (step_iteration) or conversion of the legacy topic.
    balls_pub = None
    if not use_camera or args.legacy_topics:
        from geometry_msgs.msg import PoseArray
        balls_pub = bridge.node.create_publisher(PoseArray, args.balls_topic, qos(SLOW))
    if use_camera and args.legacy_topics:
        from geometry_msgs.msg import PoseStamped   # LEGACY: one PoseStamped, only when a ball is found
        def _ball_cb(msg):
            try:
                p = msg.pose.position          # orientation (identity) ignored
                # [NEW 23/11/2026] TEMPORARY PATCH: remove the camera calibration error (--camera-offset), legacy only
                c = np.array([p.x, p.y, p.z]) - np.asarray(args.camera_offset)
                t = clock()                    # arrival time (the legacy stamp may be on another clock)
                balls_pub.publish(ball_array_to_pose_array(BallArray(Header(t), (Ball(Header(t), center=c),))))
            except Exception as e:             # a callback must never kill the ROS thread
                print(f"[camera] bad message on {args.ball_topic}: {e}")

        ball_sub = bridge.node.create_subscription(PoseStamped, args.ball_topic, _ball_cb, 1)
        print(f"LEGACY: ball from {args.ball_topic} converted to {args.balls_topic}")
        if np.any(np.asarray(args.camera_offset) != 0.0):
            print(f"TEMPORARY PATCH: camera offset {np.round(1000 * np.asarray(args.camera_offset), 1)} mm subtracted "
                  "from every ball (--camera-offset 0 0 0 to disable)")
    elif use_camera:
        print(f"Real camera: nodes/camera_node.py -> {args.balls_topic} -> pgoal (not read here)")
    else:
        print(f"{'Simulated ball + fake camera' if args.sim_ball is not None else f'Fixed ball: {args.fixed_ball}'}"
              f" -> {args.balls_topic}")
    #------------------------------------------------------------------------------------

    #--------------------REAL GRIPPER------------------------------------------------------
    # Real gripper: command out (only with --command-gripper), measured opening and object detection in
    gripper_lock = threading.Lock()
    gripper_meas = {"width": None, "state": None, "cmd": None}      # written by the ROS callbacks
    if has_gripper:
        from std_msgs.msg import Float64

        # [NEW 24/11/2026] step 5: pgripper's command, only LISTENED here (simulated gripper, --legacy-topics, log).
        # QoS STATE (R, TL): a pgripper restarted later re-sends; the last value is kept.
        def _gripper_cmd_cb(msg):
            if np.isfinite(msg.data):
                with gripper_lock:
                    gripper_meas["cmd"] = float(msg.data)

        gripper_cmd_sub = bridge.node.create_subscription(Float64, args.gripper_cmd_topic, _gripper_cmd_cb, qos(STATE))
        print(f"Listening for pgripper's command on {args.gripper_cmd_topic}")

        if args.update_state and args.legacy_topics:
            def _gripper_width_cb(msg):
                if np.isfinite(msg.data):
                    with gripper_lock:
                        gripper_meas["width"] = float(msg.data)

            gripper_width_sub = bridge.node.create_subscription(Float64, args.gripper_width_topic, _gripper_width_cb, 1)
            print(f"LEGACY: gripper opening from {args.gripper_width_topic} (state imitated from it)")
        elif args.update_state:
            from std_msgs.msg import Float32MultiArray
            def _gripper_state_cb(msg):
                try:
                    gs = gripper_state_from_array(msg.data, clock())   # the ONLY decoding of /gripper/state
                except ValueError as e:
                    print(f"[gripper] {e}: message ignored")
                    return
                with gripper_lock:
                    gripper_meas["state"] = gs

            gripper_state_sub = bridge.node.create_subscription(Float32MultiArray, args.gripper_state_topic,
                                                                _gripper_state_cb, qos(SLOW))
            print(f"Real gripper state from {args.gripper_state_topic}")

    # [NEW 24-25/11/2026] steps 5-6: inputs and outputs of the vmc
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Odometry
    from std_msgs.msg import Float32MultiArray
    from vmc_msgs.msg import Target as TargetMsg
    target_rx = {"target": None, "t": None}           # last /target received (latched) and its arrival time

    def _target_cb(msg):
        try:
            t = target_from_msg(msg)
            with gripper_lock:
                target_rx["target"], target_rx["t"] = t, clock()
        except Exception as e:
            print(f"[vmc] bad message on {args.target_topic}: {e}")

    target_sub = bridge.node.create_subscription(TargetMsg, args.target_topic, _target_cb, qos(STATE))
    tcp_pub = bridge.node.create_publisher(Odometry, args.tcp_topic, qos(FAST))
    home_pub = bridge.node.create_publisher(PoseStamped, args.home_topic, qos(STATE))
    clock_pub = None
    if not args.update_state:                         # SIMULATION: the time of the orchestrators is data.time
        from rosgraph_msgs.msg import Clock
        clock_pub = bridge.node.create_publisher(Clock, "/clock", qos(FAST))
    # fake gripper device (simulation, --legacy-topics): publishes /gripper/state for pwhere
    gripper_state_pub = None
    if has_gripper and (not args.update_state or args.legacy_topics):
        gripper_state_pub = bridge.node.create_publisher(Float32MultiArray, args.gripper_state_topic, qos(SLOW))
    print(f"Listening {args.target_topic}; publishing {args.tcp_topic} (every {args.tcp_every} steps), {args.home_topic}"
          f"{', /clock' if clock_pub else ''}{', ' + args.gripper_state_topic if gripper_state_pub else ''}")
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

    # [NEW 25/11/2026] step 6: no wait for the ball (pgoal and pwhere decide; until the first /target the vmc
    # holds the start pose = HOME)
    ref_ball = args.sim_ball if args.sim_ball is not None else args.fixed_ball    # only the fake devices know it
    ball = None if ref_ball is None else np.array(ref_ball, dtype=float)
    table_z = args.table_z                                   # [NEW 26/11/2026] always given (DEFAULTS), no longer from the ball
    tip_z = table_z + args.tip_clearance                     # height of the fingertips at grasp and release
    drop_tip = np.array([args.drop[0], args.drop[1], tip_z])
    home_tip = fingertips()                                  # start pose = "home"
    print(f"Ball: {np.round(ball, 4) if ball is not None else 'from the camera (pgoal)'} | table plane z = {table_z:.4f} m"
          f" | fingertips at grasp z = {tip_z:.4f} m")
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
                  f"{args.camera_sigma} m" + (f" | distance from the ball: {np.linalg.norm(camera_pos - ball):.2f} m"
                                              if ball is not None else ""))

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
    # [NEW 24/11/2026] The future nodes (step 1b-ii): only their own state, messages between them.
    # ------------------------------------------------------------------
    print(f"Attractor: double spring, Q_i fixed on the goal | stiff {args.stiffness:.0f} N/m up to {args.max_force} N"
          f" + soft {args.soft_stiffness:.0f} N/m up to {args.soft_force} N (totals) | damping {args.damping}")
    max_rot = 0.0                      # largest orientation error of the run [deg], printed at the end
    nominal_floor_z = table_z + args.carry_height    # nominal height of the funnel floor
    # [NEW 25/11/2026] step 6: HOME and the fixed orientation for pwhere (latched)
    home_pub.publish(pose_stamped_to_msg(Header(clock()), Pose.from_matrix(home_tip, R_desired)))
    mech = Mechanism(update_targets, goal_anchor, funnel, args.floor_speed, nominal_floor_z, model.opt.timestep,
                     args.grasp_width, has_gripper, args.goal_tau)
    if args.goal_tau > 0.0:
        print(f"Goal filter ON: tau {args.goal_tau} s (63% of a goal jump in {args.goal_tau} s, 95% in "
              f"{3 * args.goal_tau:.2f} s)")
    # [LAPTOP SIM ONLY] / --legacy-topics: driver imitated from the fingers (model, or the legacy opening topic)
    fake_gripper = FakeGripper(args.object_width_min, args.object_width_max)
    last_target = Target(Header(clock()), Target.HOME, Pose.from_matrix(home_tip, R_desired))

    # last opening received from pgripper (/hand/finger_distance); before the first one: the model fingers stay open
    gripper_cmd = GRIP_MAX_WIDTH if has_gripper else None
    last_gripper_pub = (None, -1)      # (state, step) of the last /gripper/state published by the fake gripper
    n_steps = 0                        # control steps, for /vmc/tcp every --tcp-every
    gripper_width = GRIP_MAX_WIDTH
    hand = GripperState(Header(clock()), GripperState.OPEN, GRIP_MAX_WIDTH, GRIP_MAX_WIDTH)
    legacy_width = {"w": None, "t": -np.inf}   # --legacy-topics: last opening and time it last changed
    next_sim_capture = 0.0             # time of the next capture of the fake camera

    def read_gripper(now) -> GripperState:
        """[NEW 24/11/2026] GripperState of this step: from /gripper/state (robot), or imitated (simulation, legacy)."""
        if not has_gripper:                    # no hand: always "open" (pwhere goes to the ball)
            return GripperState(Header(now), GripperState.OPEN, GRIP_MAX_WIDTH, GRIP_MAX_WIDTH)
        if args.update_state and not args.legacy_topics:
            with gripper_lock:
                gs = gripper_meas["state"]
            if gs is None:                     # nothing received yet: no information
                return GripperState(Header(now), GripperState.MOVING, q_to_width(data.qpos[fj_q]), gripper_cmd)
            return gs
        if args.update_state:                  # LEGACY: opening topic; "moving" = it changed in the last 0.3 s
            with gripper_lock:
                w = gripper_meas["width"]
            if w is None:
                return GripperState(Header(now), GripperState.MOVING, q_to_width(data.qpos[fj_q]), gripper_cmd)
            if legacy_width["w"] is None or abs(w - legacy_width["w"]) > 0.001:
                legacy_width["w"], legacy_width["t"] = w, now
            return fake_gripper.state(w, 1.0 if now - legacy_width["t"] < 0.3 else 0.0, gripper_cmd, now)
        # [LAPTOP SIM ONLY] the model fingers ARE the gripper
        return fake_gripper.state(q_to_width(data.qpos[fj_q]), data.qvel[fj_v], gripper_cmd, now)

    def finger_torque():
        """Model fingers: PD position control with a torque limit (the simulated force limit of the gripper).
        Simulation: they follow pgripper's command. Real robot: they follow the measured opening (display + fingertips)."""
        target = gripper_width if args.update_state else gripper_cmd   # real: measured opening | laptop: pgripper's command
        q_des = width_to_q(target)
        tau = args.gripper_kp * (q_des - data.qpos[fj_q]) - 0.5 * data.qvel[fj_v]
        return float(np.clip(tau, -args.gripper_torque, args.gripper_torque))

    def step_iteration():
        """[NEW 25/11/2026] One control step of the vmc (step 6: the deciders are in nodes/orchestrators_node.py):
          fake devices (simulation / --fixed-ball / --legacy-topics): /perception/balls, /gripper/state
          inputs   last /target (latched), GripperState (fake or /gripper/state)
          vmc      Target + GripperState -> Mechanism parameters -> VMC torques -> publish -> mj_step
          outputs  /vmc/tcp (every --tcp-every steps), /clock (simulation)"""
        nonlocal last_target, hand, max_rot, gripper_cmd, gripper_width, next_sim_capture, last_gripper_pub, n_steps
        # [NEW 26/11/2026] robot: the state of this step was already written by wait_state (run_loop, lockstep). The
        # old bridge.apply_incoming_state(data) here was redundant (nothing new in between) or harmful (a state arrived
        # in between was applied here and consumed, so wait_state then skipped it).
        now = clock()
        if clock_pub is not None and n_steps % args.clock_every == 0:     # [NEW 25/11/2026] SIMULATION: /clock first
            clock_pub.publish(Clock(clock=_ros_time(data.time)))

        # ---------------- camera (informer) ----------------
        # [LAPTOP SIM ONLY] Fake camera: a BallArray at EVERY capture on /perception/balls (step 6: for pgoal);
        # EMPTY when the hand covers the ball. --fixed-ball: always that position.
        if balls_pub is not None and not args.legacy_topics and data.time >= next_sim_capture:
            next_sim_capture = data.time + args.sim_cam_period
            if sim_ball_id is not None:
                p_ball = data.xpos[sim_ball_id]
                covered = (np.linalg.norm((data.site_xpos[eec_id] - p_ball)[:2]) < args.sim_occlusion
                           and data.site_xpos[eec_id][2] - p_ball[2] < 0.25)     # hand low above the ball
            else:
                p_ball, covered = ball, False
            seen = () if covered else (Ball(Header(now), center=p_ball),)    # Ball copies the position
            balls_pub.publish(ball_array_to_pose_array(BallArray(Header(now), seen)))

        # ---------------- informers: vmc -> TcpState, gripper -> GripperState ----------------
        tip = fingertips()                          # = TCP site
        tcp_state = TcpState(Header(now), Pose.from_matrix(tip, data.site_xmat[eec_id].reshape(3, 3)),
                             linear_velocity=eec_site.state(model, data).linear_velocity)
        if has_gripper:                             # [NEW 24/11/2026] step 5: pgripper's last command (ROS thread)
            with gripper_lock:
                cmd = gripper_meas["cmd"]
            if cmd is not None and cmd != gripper_cmd:
                gripper_cmd = cmd
                print(f"[gripper] t = {data.time:6.2f} s received command {1000 * gripper_cmd:.0f} mm "
                      f"({KIND_NAMES[last_target.kind]}, hand {STATE_NAMES[hand.state]})")
        hand = read_gripper(now)
        gripper_width = hand.width
        if gripper_state_pub is not None and (hand.state != last_gripper_pub[0]
                                              or n_steps - last_gripper_pub[1] >= args.sim_gripper_every):
            gripper_state_pub.publish(Float32MultiArray(data=gripper_state_to_array(hand)))   # fake driver
            last_gripper_pub = (hand.state, n_steps)

        # ---------------- target from pwhere (separate process since step 6) ----------------
        with gripper_lock:
            target = target_rx["target"]
        if target is None:
            target = last_target                     # before the first /target: hold the start pose (HOME)
        n_steps += 1
        if n_steps % args.tcp_every == 0:                                   # /vmc/tcp: 100 Hz
            tcp_pub.publish(tcp_state_to_odometry(tcp_state))
        if target is not last_target and (target.kind != last_target.kind or n_steps == 1):
            print(f"[vmc] t = {data.time:6.2f} s target {KIND_NAMES[last_target.kind]} -> {KIND_NAMES[target.kind]} "
                  f"(hand {STATE_NAMES[hand.state]})")
        last_target = target

        # ---------------- vmc: virtual mechanism (H5's, unchanged) ----------------
        mech.set_target(target, hand, tip)
        max_rot = max(max_rot, np.rad2deg(rotation_angle(data.site_xmat[eec_id].reshape(3, 3), R_desired)))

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
        orientation error | age of the last /target (latched, published only on change: NOT staleness) |
        gripper command, measured opening, gripper state | current force of each repulsive field
        (camera: largest of its points) | joint closest to its limit and its margin."""
        
        tip = fingertips()
        current_goal, current_goal_kind = last_target.tcp.position, KIND_NAMES[last_target.kind]
        err = tip - current_goal
        with gripper_lock:
            t_rx = target_rx["t"]
        age = clock() - t_rx if t_rx is not None else np.inf          # [NEW 25/11/2026] age of the last /target
        rot_err = np.rad2deg(rotation_angle(data.site_xmat[eec_id].reshape(3, 3), R_desired))
        q = data.qpos[arm_qpos]
        margins = np.minimum(q - arm_range[:, 0], arm_range[:, 1] - q)
        j = int(np.argmin(margins))
        age_txt = f"{age:4.1f} s"          # /target is latched and published only on change: age is not staleness
        grip_txt = ""
        if has_gripper:
            grip_txt = (f" | grip cmd {1000 * gripper_cmd:3.0f} meas {1000 * gripper_width:5.1f} mm"
                        f" {STATE_NAMES[hand.state]}")
        # [NEW 16/11/2026] force of each repulsive field in N (camera: the largest of its two points)
        f_max = {}
        for kind, _, force in field_forces():
            f_max[kind] = max(f_max.get(kind, 0.0), float(np.linalg.norm(force)))
        field_txt = " | F " + " ".join(f"{kind} {f:4.1f}" for kind, f in f_max.items()) + " N" if f_max else ""
        return (f"{current_goal_kind:4s} | tip->goal xy {1000 * np.linalg.norm(err[:2]):6.1f} z {1000 * err[2]:+7.1f} mm"
                f" | tip z-table {1000 * (tip[2] - table_z):6.1f} mm | rot {rot_err:5.2f} deg"
                f" | target age {age_txt}{grip_txt}{field_txt} | limit q{j + 1} {margins[j]:.2f} rad")

    def draw(scene):
        """Viewer: measured ball (white), goal (blue), fingertips (green), drop (magenta), Q_i, springs,
        funnel shape (light blue lines) and repulsive forces (arrows: funnel light blue, table orange, camera red)."""
        current_goal = last_target.tcp.position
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
    if sim_ball_id is not None:        # [LAPTOP SIM ONLY] [NEW 24/11/2026] result of the cycle (regression check)
        b = data.xpos[sim_ball_id]
        print(f"Ball at the end: {np.round(b, 4)} | distance from the drop point "
              f"{1000 * np.linalg.norm(b[:2] - np.asarray(args.drop)[:2]):.1f} mm")
    if bridge is not None:
        bridge.stop()


if __name__ == "__main__":
    main()
