#!/usr/bin/env python3
"""[NEW 25/11/2026] pwhere: where the TCP must go and why (the Target) (node architecture, card 20).

The ONLY copy of the class Pwhere (step 6): used by nodes/pwhere_node.py (the ROS node, also inside
nodes/orchestrators_node.py). The reference of the same logic inside one process is the tag nodi-1b-ii.
Pure Python + numpy, no ROS: it receives and returns the messages of nodes/interfaces.py.
"""

from pathlib import Path
import sys

THESIS_DIR = Path(__file__).resolve().parents[1]          # examples/thesis (for "nodes.interfaces")
if str(THESIS_DIR) not in sys.path:
    sys.path.insert(0, str(THESIS_DIR))

import numpy as np

from nodes.interfaces import Ball, GripperState, Header, Pose, Target


class Pwhere:
    """Goal object + gripper state -> Target (kind + TCP pose). Rules of card 20:
      - decides the kind ONLY on the stable gripper states (decision 9); MOVING = no new information, kind unchanged:
            HOLDING                    -> DROP
            OPEN + valid ball          -> BALL
            otherwise (OPEN without a valid ball, CLOSED_EMPTY, FAULT) -> HOME
      - valid ball (decision 17): captured AFTER the start of the last closing AND after the last HOLDING (a ball
        seen in the hand, also mid-air while carrying, is never a goal), and younger than ball_timeout;
      - TCP pose: BALL -> x, y of the goal object, z = max(centre - grasp_below_centre, tcp_z_min) (follows the goal
        object also while the kind is held); DROP -> drop point; HOME -> start pose. Orientation fixed.
    Memory: the last kind (= what /target already holds) and two instants read from the gripper state."""

    def __init__(self, drop_tcp, home_tcp, tcp_z_min, grasp_below_centre, ball_timeout, R_desired):
        self.drop_tcp = np.array(drop_tcp, dtype=float)
        self.home_tcp = np.array(home_tcp, dtype=float)
        self.tcp_z_min = tcp_z_min
        self.grasp_below_centre = grasp_below_centre
        self.ball_timeout = ball_timeout
        self.orientation = Pose.from_matrix(np.zeros(3), R_desired).orientation   # fixed for the whole run
        self.kind = Target.HOME
        self.ball_tcp = None              # last BALL pose (kept if the goal object disappears while the kind is BALL)
        self.t_close_start = -np.inf      # stamp of the first gripper state with a "close" command (width_cmd)
        self.t_last_holding = -np.inf     # stamp of the last HOLDING state
        self._was_closing = False

    def step(self, goal: Ball, hand: GripperState, now: float) -> Target:
        stamp = hand.header.stamp
        if hand.closing and not self._was_closing:
            self.t_close_start = stamp
        self._was_closing = hand.closing
        if hand.state == GripperState.HOLDING:
            self.t_last_holding = stamp
        ball_valid = (goal.valid and goal.header.stamp > max(self.t_close_start, self.t_last_holding)
                      and now - goal.header.stamp < self.ball_timeout)
        if hand.state != GripperState.MOVING:            # decision 9
            if hand.state == GripperState.HOLDING:
                self.kind = Target.DROP
            elif hand.state == GripperState.OPEN and ball_valid:
                self.kind = Target.BALL
            else:
                self.kind = Target.HOME
        if self.kind == Target.BALL:
            if goal.valid:
                self.ball_tcp = np.array([goal.center[0], goal.center[1],
                                          max(goal.center[2] - self.grasp_below_centre, self.tcp_z_min)])
            tcp = self.ball_tcp if self.ball_tcp is not None else self.home_tcp
        elif self.kind == Target.DROP:
            tcp = self.drop_tcp
        else:
            tcp = self.home_tcp
        return Target(Header(now), self.kind, Pose(tcp, self.orientation))
