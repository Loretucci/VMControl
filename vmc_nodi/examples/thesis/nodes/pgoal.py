#!/usr/bin/env python3
"""[NEW 25/11/2026] pgoal: the choice of the ball to grasp (node architecture, card 20).

The ONLY copy of the class Pgoal (step 6): used by nodes/pgoal_node.py (the ROS node, also inside
nodes/orchestrators_node.py). The reference of the same logic inside one process is the tag nodi-1b-ii.
Pure Python + numpy, no ROS: it receives and returns the messages of nodes/interfaces.py.
"""

from pathlib import Path
import sys

THESIS_DIR = Path(__file__).resolve().parents[1]          # examples/thesis (for "nodes.interfaces")
if str(THESIS_DIR) not in sys.path:
    sys.path.insert(0, str(THESIS_DIR))

import numpy as np

from nodes.interfaces import Ball, BallArray


class Pgoal:
    """Chooses the ball to grasp from what the camera sees (BallArray at every capture, also empty).

    Per capture: keep the balls inside the workspace and NOT delivered (centre within drop_radius of the drop
    point, decision 10: the ball just released is a new capture and would be picked again forever); among them the
    one closest to the current choice ("one wins": the sum of two attractors would have a minimum in the middle),
    or the first one if there is no choice yet. With confirm_tol > 0 it must agree with the ball chosen in the
    PREVIOUS capture. An empty capture changes nothing: the choice is kept (pwhere decides if it is still valid).
    [NEW 26/11/2026] on_balls() and goal_object() are called one after the other by the same callback of
    nodes/pgoal_node.py (one thread): no lock needed (it was there for the single process of step 1b).
    """

    def __init__(self, confirm_tol, workspace, drop_xy, drop_radius):
        self.confirm_tol = confirm_tol
        self.ws = np.asarray(workspace, dtype=float).reshape(3, 2)   # [[xmin, xmax], [ymin, ymax], [zmin, zmax]]
        self.drop_xy = np.asarray(drop_xy, dtype=float)[:2]
        self.drop_radius = drop_radius
        self._candidate = None          # ball chosen in the previous capture (Ball), waiting for confirmation
        self._goal = Ball.none()        # current choice (stamp = capture time of its last measurement)
        self.n_rejected = 0             # balls outside the workspace
        self.n_delivered = 0            # balls discarded as delivered

    def _usable(self, b: Ball) -> bool:
        if np.any(b.center < self.ws[:, 0]) or np.any(b.center > self.ws[:, 1]):
            self.n_rejected += 1
            return False
        if np.linalg.norm(b.center[:2] - self.drop_xy) < self.drop_radius:
            self.n_delivered += 1
            return False
        return True

    def on_balls(self, balls: BallArray):
        usable = [b for b in balls.balls if b.valid and self._usable(b)]
        if not usable:
            self._candidate = None
            return
        ref = self._goal.center if self._goal.valid else None
        chosen = usable[0] if ref is None else min(usable, key=lambda b: float(np.linalg.norm(b.center - ref)))
        confirmed = (self.confirm_tol <= 0 or (self._candidate is not None and
                     np.linalg.norm(chosen.center - self._candidate.center) < self.confirm_tol))
        self._candidate = chosen
        if confirmed:
            self._goal = chosen

    def goal_object(self) -> Ball:
        """Current choice, or Ball.none() (valid = False)."""
        return self._goal
