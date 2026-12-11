"""State snapshots and MuJoCo-backed object handles."""

from __future__ import annotations

from dataclasses import dataclass, field
import warnings
from typing import Any, Protocol

import numpy as np
import mujoco



def _rotation(value: np.ndarray | None) -> np.ndarray:
    if value is None:
        return np.eye(3)
    array = np.asarray(value, dtype=float)
    if array.shape == (9,):
        array = array.reshape(3, 3)
    if array.shape != (3, 3):
        raise ValueError("rotation must have shape (3, 3) or (9,)")
    return array.copy()


@dataclass
class ObjectState:
    """A world-frame snapshot consumed by virtual force components."""

    position: np.ndarray
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    linear_velocity: np.ndarray | None = None
    angular_velocity: np.ndarray | None = None
    timestamp: float | None = None

    def __post_init__(self) -> None:
        self.position = np.asarray(self.position, dtype=float).reshape(3).copy()
        self.rotation = _rotation(self.rotation)
        if self.linear_velocity is not None:
            self.linear_velocity = np.asarray(self.linear_velocity, dtype=float).reshape(3).copy()
        if self.angular_velocity is not None:
            self.angular_velocity = np.asarray(self.angular_velocity, dtype=float).reshape(3).copy()


class StateProvider(Protocol):
    """Protocol implemented by objects that can produce a current state."""

    def state(self, model: Any, data: Any) -> ObjectState:
        ...


class MuJoCoBody:
    """State provider and force endpoint for a MuJoCo body origin."""

    def __init__(self, body_id: int, name: str | None = None) -> None:
        self.body_id = int(body_id)
        self.name = name or f"body_{body_id}"

    def state(self, model: Any, data: Any) -> ObjectState:
        point = data.xpos[self.body_id]
        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))
        mujoco.mj_jac(model, data, jacp, jacr, point, self.body_id)
        return ObjectState(
            position=point,
            rotation=data.xmat[self.body_id].reshape(3, 3),
            linear_velocity=jacp @ data.qvel,
            angular_velocity=jacr @ data.qvel,
            timestamp=float(data.time),
        )

    def apply_force(self, model: Any, data: Any, force: np.ndarray) -> None:
        """Accumulate a world-frame force and/or torque at the body origin."""
        arr = np.asarray(force, dtype=float).flatten()
        if len(arr) == 6:
            f = arr[:3]
            t = arr[3:]
        else:
            f = arr[:3]
            t = np.zeros(3)
        point = data.xpos[self.body_id]
        mujoco.mj_applyFT(model, data, f, t, point, self.body_id, data.qfrc_applied)


class MuJoCoSite:
    """State provider and force endpoint for a MuJoCo site."""

    def __init__(self, site_id: int, name: str | None = None) -> None:
        self.site_id = int(site_id)
        self.name = name or f"site_{site_id}"

    def state(self, model: Any, data: Any) -> ObjectState:
        point = data.site_xpos[self.site_id]
        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jacp, jacr, self.site_id)
        return ObjectState(
            position=point,
            rotation=data.site_xmat[self.site_id].reshape(3, 3),
            linear_velocity=jacp @ data.qvel,
            angular_velocity=jacr @ data.qvel,
            timestamp=float(data.time),
        )

    def apply_force(self, model: Any, data: Any, force: np.ndarray) -> None:
        """Accumulate a world-frame force and/or torque at the site location."""
        body_id = int(model.site_bodyid[self.site_id])
        arr = np.asarray(force, dtype=float).flatten()
        if len(arr) == 6:
            f = arr[:3]
            t = arr[3:]
        else:
            f = arr[:3]
            t = np.zeros(3)
        mujoco.mj_applyFT(
            model,
            data,
            f,
            t,
            data.site_xpos[self.site_id],
            body_id,
            data.qfrc_applied,
        )


class MuJoCoMocap:
    """Mocap state provider with finite-difference velocity estimation."""

    def __init__(self, mocap_id: int, name: str | None = None) -> None:
        self.mocap_id = int(mocap_id)
        self.name = name or f"mocap_{mocap_id}"
        self._previous_position: np.ndarray | None = None
        self._previous_time: float | None = None
        self._warned = False

    def state(self, model: Any, data: Any) -> ObjectState:
        position = data.mocap_pos[self.mocap_id].copy()
        timestamp = float(data.time)
        velocity = None
        if self._previous_position is not None and self._previous_time is not None:
            dt = timestamp - self._previous_time
            if dt > 0.0:
                velocity = (position - self._previous_position) / dt
        if velocity is None and not self._warned:
            warnings.warn(
                f"Velocity for {self.name} is unavailable; using zero until two samples exist.",
                RuntimeWarning,
                stacklevel=2,
            )
            self._warned = True
        self._previous_position = position
        self._previous_time = timestamp
        rot_mat = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rot_mat, data.mocap_quat[self.mocap_id])
        return ObjectState(
            position=position,
            rotation=rot_mat.reshape(3, 3),
            linear_velocity=velocity,
            timestamp=timestamp,
        )


class StaticObject:
    """User-defined object whose state is supplied directly."""

    def __init__(self, state: ObjectState, name: str = "object") -> None:
        self._state = state
        self.name = name

    def set_state(self, state: ObjectState) -> None:
        self._state = state

    def state(self, model: Any, data: Any) -> ObjectState:
        return self._state
