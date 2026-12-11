#!/usr/bin/env python3
"""[NEW 24/11/2026] pgripper: the decision "open / close the hand" (node architecture, card 20).

The ONLY copy of the class Pgripper (step 5): used by nodes/pgripper_node.py (the ROS node). The reference of the
same logic inside one process is the tag nodi-1b-ii (nodes/H5_nodes.py at step 1b-ii, now nodes/vmc_node.py).
Pure Python + numpy, no ROS: it receives and returns the messages of nodes/interfaces.py.
"""

from pathlib import Path
import sys

THESIS_DIR = Path(__file__).resolve().parents[1]          # examples/thesis (for "nodes.interfaces")
if str(THESIS_DIR) not in sys.path:
    sys.path.insert(0, str(THESIS_DIR))

import numpy as np

from nodes.interfaces import Target, TcpState


class Pgripper:
    """Target + TcpState -> opening command [m]. Does NOT read the hand (decision 3): only the TCP error with
    hysteresis ("arrived" below close_tol / drop_tol and slower than close_speed, "no longer" above reopen_tol)
    and the kind of the target:
        kind    arrived and still        otherwise
        BALL    close (close_width)      open (grasp_width)
        DROP    open (release_width)     stay closed (close_width)
        HOME    open (grasp_width)       open (grasp_width)
    A new kind starts "not arrived" (a grasp that has just succeeded -> DROP -> the hand stays closed)."""

    def __init__(self, close_tol, drop_tol, close_speed, reopen_tol, grasp_width, release_width, close_width):
        self.close_tol, self.drop_tol, self.close_speed = close_tol, drop_tol, close_speed
        self.reopen_tol = reopen_tol      # [NEW 26/11/2026] was exit_tol: same name as --reopen-tol
        self.grasp_width, self.release_width, self.close_width = grasp_width, release_width, close_width
        self.kind = None
        self.arrived = False

    def step(self, target: Target, tcp_state: TcpState) -> float:
        if target.kind != self.kind:
            self.kind, self.arrived = target.kind, False
        err = tcp_state.pose.position - target.tcp.position
        e_xy, e_z = float(np.linalg.norm(err[:2])), abs(float(err[2]))
        if self.arrived:
            if e_xy > self.reopen_tol or e_z > self.reopen_tol:
                self.arrived = False
        else:
            tol = self.drop_tol if target.kind == Target.DROP else self.close_tol
            self.arrived = e_xy < tol and e_z < tol and tcp_state.speed < self.close_speed
        if target.kind == Target.BALL:
            return self.close_width if self.arrived else self.grasp_width
        if target.kind == Target.DROP:
            return self.release_width if self.arrived else self.close_width
        return self.grasp_width
