"""Virtual Slider mechanism for straight-line waypoint following with Virtual Model Control."""

from __future__ import annotations

from enum import Enum
import threading
from typing import Sequence
import numpy as np


class TraversalOrder(str, Enum):
    """Trajectory progression mode between waypoints."""

    LOOP = "loop"
    PING_PONG = "ping_pong"
    ONCE = "once"


def project_point_onto_segment(
    point: np.ndarray,
    p_start: np.ndarray,
    p_end: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Projects a 3D point onto a line segment [p_start, p_end].

    Returns:
        tuple[np.ndarray, float, float]: (projected_point, clamped_t, distance)
    """
    v = p_end - p_start
    length_sq = float(np.dot(v, v))
    if length_sq < 1e-12:
        dist = float(np.linalg.norm(point - p_start))
        return p_start.copy(), 0.0, dist

    t = float(np.dot(point - p_start, v) / length_sq)
    t_clamped = max(0.0, min(1.0, t))
    proj = p_start + t_clamped * v
    dist = float(np.linalg.norm(point - proj))
    return proj, t_clamped, dist


class VirtualSlider:
    """Virtual Slider mechanism that moves along straight lines between waypoints.

    In Virtual Model Control (VMC), a virtual slider acts as a fictitious carriage
    gliding continuously between target waypoints. The robot end-effector is coupled
    to the slider via virtual springs and dampers.

    Key Features:
    - Moves along straight-line segments connecting consecutive waypoints.
    - Non-looping by default (ONCE mode: first sphere to last sphere).
    - Error-gating: slows down or pauses if the robot end-effector lags behind,
      ensuring tight tracking.
    - Path projection & dynamic adaptation: when waypoints (or endpoints) change,
      the slider automatically snaps to the closest point on the newly formed path
      and smoothly continues motion towards the goal without position jumps.
    - Thread-safe for external asynchronous updates.
    """

    def __init__(
        self,
        waypoints: Sequence[np.ndarray | Sequence[float]],
        speed: float = 0.12,
        order: TraversalOrder = TraversalOrder.ONCE,
        arrival_threshold: float = 0.015,
        lag_tolerance: float = 0.04,
        start_waypoint_idx: int = 0,
    ) -> None:
        """Initialize the VirtualSlider.

        Args:
            waypoints: Ordered list of 3D points [p0, p1, ..., pN-1].
            speed: Nominal slider linear speed in m/s.
            order: Traversal progression mode (ONCE, LOOP, PING_PONG). Defaults to ONCE.
            arrival_threshold: Distance in meters to target waypoint to advance segment.
            lag_tolerance: Maximum allowable tracking distance before error-gating
                           attenuates slider forward velocity.
            start_waypoint_idx: Waypoint index to place the slider initially.
        """
        if len(waypoints) < 2:
            raise ValueError("VirtualSlider requires at least 2 waypoints.")

        self._lock = threading.Lock()
        self._waypoints = [np.asarray(w, dtype=float).copy() for w in waypoints]
        self.speed = float(speed)
        self.order = TraversalOrder(order)
        self.arrival_threshold = float(arrival_threshold)
        self.lag_tolerance = float(lag_tolerance)

        self._current_idx = int(start_waypoint_idx) % len(self._waypoints)
        self._forward = True
        self._next_idx = self._compute_next_index(self._current_idx)

        # Slider state: continuous 3D position and velocity
        self._pos = self._waypoints[self._current_idx].copy()
        self._vel = np.zeros(3)

    def _compute_next_index(self, current_idx: int) -> int:
        n = len(self._waypoints)
        if self.order == TraversalOrder.LOOP:
            return (current_idx + 1) % n
        elif self.order == TraversalOrder.PING_PONG:
            if self._forward:
                if current_idx + 1 >= n:
                    self._forward = False
                    return max(0, n - 2)
                return current_idx + 1
            else:
                if current_idx - 1 < 0:
                    self._forward = True
                    return min(n - 1, 1)
                return current_idx - 1
        elif self.order == TraversalOrder.ONCE:
            return min(current_idx + 1, n - 1)
        return (current_idx + 1) % n

    @property
    def pos(self) -> np.ndarray:
        """Current 3D position of the slider."""
        with self._lock:
            return self._pos.copy()

    @property
    def vel(self) -> np.ndarray:
        """Current 3D velocity of the slider."""
        with self._lock:
            return self._vel.copy()

    @property
    def current_idx(self) -> int:
        """Index of the waypoint from which the current segment originates."""
        with self._lock:
            return self._current_idx

    @property
    def next_idx(self) -> int:
        """Index of the target waypoint the slider is currently moving towards."""
        with self._lock:
            return self._next_idx

    @property
    def waypoints(self) -> list[np.ndarray]:
        """Copy of current waypoints list."""
        with self._lock:
            return [w.copy() for w in self._waypoints]

    @property
    def is_finished(self) -> bool:
        """Returns True if the slider reached the final destination in ONCE mode."""
        with self._lock:
            if self.order != TraversalOrder.ONCE:
                return False
            n = len(self._waypoints)
            if self._current_idx == n - 1 and self._next_idx == n - 1:
                return np.linalg.norm(self._pos - self._waypoints[-1]) <= self.arrival_threshold
            return False

    def snap_to_closest_point(self, pos: np.ndarray | None = None) -> tuple[np.ndarray, int, int]:
        """Projects a 3D position (defaults to current slider position) onto the closest point on the path.

        Updates internal slider position and active segment indices so motion immediately
        continues along the newly formed path towards the final goal.

        Returns:
            tuple[np.ndarray, int, int]: (projected_pos, new_current_idx, new_next_idx)
        """
        with self._lock:
            query_pos = self._pos if pos is None else np.asarray(pos, dtype=float)
            n = len(self._waypoints)
            num_segments = n if self.order == TraversalOrder.LOOP else n - 1

            best_dist = float("inf")
            best_proj = query_pos.copy()
            best_seg = 0
            best_t = 0.0

            for i in range(num_segments):
                p_start = self._waypoints[i]
                p_end = self._waypoints[(i + 1) % n]
                proj, t, dist = project_point_onto_segment(query_pos, p_start, p_end)
                if dist < best_dist:
                    best_dist = dist
                    best_proj = proj
                    best_seg = i
                    best_t = t

            self._pos = best_proj.copy()
            # If projected very close to end of segment, advance to next segment
            if best_t >= 0.999:
                self._current_idx = min(best_seg + 1, n - 1)
                self._next_idx = self._compute_next_index(self._current_idx)
            else:
                self._current_idx = best_seg
                self._next_idx = (best_seg + 1) % n if self.order == TraversalOrder.LOOP else min(best_seg + 1, n - 1)

            return self._pos.copy(), self._current_idx, self._next_idx

    def update_endpoints(
        self,
        first_pos: np.ndarray | Sequence[float] | None = None,
        last_pos: np.ndarray | Sequence[float] | None = None,
        snap_to_closest: bool = True,
    ) -> None:
        """Atomically updates the first and/or last waypoints (endpoints) of the path.

        Args:
            first_pos: New 3D position for the first waypoint (index 0).
            last_pos: New 3D position for the last waypoint (index -1).
            snap_to_closest: If True, snaps the current slider position to the closest
                             point on the updated path and smoothly resumes motion.
        """
        with self._lock:
            if first_pos is not None:
                self._waypoints[0] = np.asarray(first_pos, dtype=float).copy()
            if last_pos is not None:
                self._waypoints[-1] = np.asarray(last_pos, dtype=float).copy()

        if snap_to_closest:
            self.snap_to_closest_point()

    def update_waypoints(
        self,
        new_waypoints: Sequence[np.ndarray | Sequence[float]],
        snap_to_closest: bool = True,
    ) -> None:
        """Atomically update the entire collection of waypoints.

        Args:
            new_waypoints: New sequence of 3D points.
            snap_to_closest: If True, moves the slider to the closest point on the new path.
        """
        if len(new_waypoints) < 2:
            raise ValueError("Waypoints collection must contain at least 2 points.")

        with self._lock:
            self._waypoints = [np.asarray(w, dtype=float).copy() for w in new_waypoints]

        if snap_to_closest:
            self.snap_to_closest_point()
        else:
            with self._lock:
                self._current_idx = min(self._current_idx, len(self._waypoints) - 1)
                self._next_idx = self._compute_next_index(self._current_idx)

    def update_waypoint(
        self,
        index: int,
        new_pos: np.ndarray | Sequence[float],
        snap_to_closest: bool = True,
    ) -> None:
        """Atomically update a single waypoint coordinate."""
        with self._lock:
            if 0 <= index < len(self._waypoints):
                self._waypoints[index] = np.asarray(new_pos, dtype=float).copy()

        if snap_to_closest:
            self.snap_to_closest_point()

    def step(self, dt: float, ee_pos: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Advance the slider along the line segments by time step dt.

        Args:
            dt: Time step duration in seconds.
            ee_pos: Current end-effector position of the robot (optional). If provided,
                    enforces error-gating to prevent the slider from outrunning the robot.

        Returns:
            tuple[np.ndarray, np.ndarray]: (slider_pos, slider_vel)
        """
        with self._lock:
            if dt <= 0.0:
                return self._pos.copy(), self._vel.copy()

            target_pos = self._waypoints[self._next_idx]
            disp = target_pos - self._pos
            dist = float(np.linalg.norm(disp))

            # Check if slider reached the destination waypoint
            if dist <= self.arrival_threshold:
                if self.order == TraversalOrder.ONCE and self._next_idx == len(self._waypoints) - 1:
                    # Arrived at final destination: halt motion at endpoint
                    self._current_idx = self._next_idx
                    self._pos = target_pos.copy()
                    self._vel = np.zeros(3)
                    return self._pos.copy(), self._vel.copy()

                # Advance segment
                self._current_idx = self._next_idx
                self._next_idx = self._compute_next_index(self._current_idx)
                target_pos = self._waypoints[self._next_idx]
                disp = target_pos - self._pos
                dist = float(np.linalg.norm(disp))

            if dist < 1e-7:
                self._vel = np.zeros(3)
                return self._pos.copy(), self._vel.copy()

            direction = disp / dist

            # Compute effective velocity with error-gating
            effective_speed = self.speed
            if ee_pos is not None:
                tracking_error = float(np.linalg.norm(self._pos - ee_pos))
                if tracking_error > self.lag_tolerance:
                    # Smooth sigmoidal attenuation when robot lags behind
                    excess = tracking_error - self.lag_tolerance
                    decay = np.exp(-30.0 * excess)
                    effective_speed *= max(0.05, float(decay))

            step_dist = effective_speed * dt

            if step_dist >= dist:
                # Arrive at waypoint within this time step
                self._pos = target_pos.copy()
                self._vel = direction * effective_speed

                if self.order == TraversalOrder.ONCE and self._next_idx == len(self._waypoints) - 1:
                    self._current_idx = self._next_idx
                    self._vel = np.zeros(3)
                else:
                    self._current_idx = self._next_idx
                    self._next_idx = self._compute_next_index(self._current_idx)
            else:
                self._pos += direction * step_dist
                self._vel = direction * effective_speed

            return self._pos.copy(), self._vel.copy()

