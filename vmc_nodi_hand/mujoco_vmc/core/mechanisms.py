"""Enabled object-to-object virtual-force mechanisms and connections."""

from __future__ import annotations

from dataclasses import dataclass, field
import warnings
from typing import Any

import numpy as np
import mujoco

from .frames import FrameReference, force_to_world, resolve_frame, transform_state
from .state import ObjectState, StateProvider


def _combine_wrenches(w1: np.ndarray, w2: np.ndarray) -> np.ndarray:
    """Combines two force/torque vectors, promoting 3D to 6D if needed."""
    a = np.asarray(w1, dtype=float).flatten()
    b = np.asarray(w2, dtype=float).flatten()
    if len(a) == 6 or len(b) == 6:
        res = np.zeros(6)
        if len(a) == 6:
            res += a
        else:
            res[:3] += a[:3]
        if len(b) == 6:
            res += b
        else:
            res[:3] += b[:3]
        return res
    return a[:3] + b[:3]


@dataclass
class VirtualConnection:
    """Connect two state providers with one or more virtual components."""

    source: StateProvider
    target: StateProvider
    components: list[Any] = field(default_factory=list)
    frame: FrameReference | ObjectState = FrameReference.WORLD
    transform_to_world: bool = True
    enabled: bool = True
    apply_to_source: bool = True
    apply_to_target: bool = True
    name: str = "connection"
    _warned_missing_velocity: bool = field(default=False, init=False, repr=False)

    def _compute_local_force(self, model: mujoco.MjModel, data: mujoco.MjData) -> tuple[np.ndarray, ObjectState]:
        has_rotational = any(getattr(c, "is_rotational", False) for c in self.components)
        dim = 6 if has_rotational else 3

        if not self.enabled:
            return np.zeros(dim), ObjectState(np.zeros(3))

        source_state = self.source.state(model, data)
        target_state = self.target.state(model, data)
        if self.frame == FrameReference.WORLD:   # world frame: the states are already world-frame, no transform
            local_frame = None
            source_local, target_local = source_state, target_state
        else:
            local_frame = resolve_frame(self.frame, source_state, target_state)
            source_local = transform_state(source_state, local_frame)
            target_local = transform_state(target_state, local_frame)

        if any(getattr(component, "requires_velocity", False) for component in self.components):
            has_linear_damper = any(
                getattr(c, "requires_velocity", False) and not getattr(c, "is_rotational", False)
                for c in self.components
            )
            has_angular_damper = any(
                getattr(c, "requires_velocity", False) and getattr(c, "is_rotational", False)
                for c in self.components
            )
            if has_linear_damper and (source_local.linear_velocity is None or target_local.linear_velocity is None):
                if not self._warned_missing_velocity:
                    warnings.warn(
                        f"{self.name} has a linear damper but an endpoint has no linear velocity; using zero velocity.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    self._warned_missing_velocity = True
            if has_angular_damper and (source_local.angular_velocity is None or target_local.angular_velocity is None):
                if not self._warned_missing_velocity:
                    warnings.warn(
                        f"{self.name} has an angular damper but an endpoint has no angular velocity; using zero velocity.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    self._warned_missing_velocity = True

        wrench_local = np.zeros(6)
        for component in self.components:
            if getattr(component, "enabled", True):
                val = np.asarray(component.compute_force(source_local, target_local), dtype=float).flatten()
                if getattr(component, "is_rotational", False):
                    wrench_local[3:] += val[:3]
                else:
                    if len(val) == 6:
                        wrench_local += val
                    elif len(val) == 3:
                        wrench_local[:3] += val

        if not has_rotational:
            return wrench_local[:3], local_frame
        return wrench_local, local_frame

    def compute_force(self, model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
        force_local, local_frame = self._compute_local_force(model, data)
        if self.transform_to_world and local_frame is not None:
            return force_to_world(force_local, local_frame)
        return force_local

    def compute_world_force(self, model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
        """Compute this connection's force/wrench in world coordinates."""
        force_local, local_frame = self._compute_local_force(model, data)
        if local_frame is None:                  # world frame: already in world coordinates
            return force_local
        return force_to_world(force_local, local_frame)

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def set_one_way(self, apply_to_source: bool = True, apply_to_target: bool = True) -> None:
        """Configure whether forces are applied bidirectionally or one-way."""
        self.apply_to_source = bool(apply_to_source)
        self.apply_to_target = bool(apply_to_target)

    def update_components(self, **parameters: Any) -> None:
        """Update the same parameters on every component that accepts them."""
        for component in self.components:
            self.update_component(component, **parameters)

    def update_component(self, component: int | Any, **parameters: Any) -> None:
        """Update one component by index or object."""
        selected = self.components[component] if isinstance(component, int) else component
        if selected not in self.components:
            raise ValueError("component is not attached to this connection")
        update = getattr(selected, "update", None)
        if update is None:
            warnings.warn(f"{selected!r} does not support runtime updates", RuntimeWarning, stacklevel=2)
        else:
            update(**parameters)


class VirtualMechanism:
    """Computes all enabled connections and applies interaction forces/wrenches."""

    def __init__(self, connections: list[VirtualConnection] | None = None) -> None:
        self.connections = list(connections or [])

    def add(self, connection: VirtualConnection) -> VirtualConnection:
        self.connections.append(connection)
        return connection

    def compute_forces(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict[StateProvider, np.ndarray]:
        forces: dict[StateProvider, np.ndarray] = {}
        for connection in self.connections:
            if not connection.enabled:
                continue
            force = connection.compute_world_force(model, data)
            if connection.apply_to_source:
                prev = forces.get(connection.source)
                forces[connection.source] = force.copy() if prev is None else _combine_wrenches(prev, force)
            if connection.apply_to_target:
                neg_force = -force
                prev = forces.get(connection.target)
                forces[connection.target] = neg_force.copy() if prev is None else _combine_wrenches(prev, neg_force)
        return forces

    def apply(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict[StateProvider, np.ndarray]:
        forces = self.compute_forces(model, data)
        for endpoint, force in forces.items():
            apply_force = getattr(endpoint, "apply_force", None)
            if apply_force is not None:
                apply_force(model, data, force)
        return forces


