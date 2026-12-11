"""Reference-frame resolution and state transformations."""

from enum import Enum
import numpy as np

from .state import ObjectState


class FrameReference(str, Enum):
    WORLD = "world"
    SOURCE = "source"
    TARGET = "target"


def resolve_frame(reference: FrameReference | ObjectState, source: ObjectState, target: ObjectState) -> ObjectState:
    if reference == FrameReference.WORLD:
        return ObjectState(np.zeros(3), np.eye(3), np.zeros(3), np.zeros(3))
    if reference == FrameReference.SOURCE:
        return source
    if reference == FrameReference.TARGET:
        return target
    if isinstance(reference, ObjectState):
        return reference
    raise ValueError(f"Unsupported frame reference: {reference}")


def transform_state(state: ObjectState, frame: ObjectState) -> ObjectState:
    """Express a world-frame state in ``frame`` coordinates."""
    rotation = frame.rotation
    position_delta = state.position - frame.position
    frame_linear_velocity = frame.linear_velocity if frame.linear_velocity is not None else np.zeros(3)
    frame_angular_velocity = frame.angular_velocity if frame.angular_velocity is not None else np.zeros(3)
    relative_velocity = state.linear_velocity
    if relative_velocity is not None:
        relative_velocity = rotation.T @ (
            relative_velocity - frame_linear_velocity - np.cross(frame_angular_velocity, position_delta)
        )
    angular_velocity = state.angular_velocity
    if angular_velocity is not None:
        angular_velocity = rotation.T @ (angular_velocity - frame_angular_velocity)
    return ObjectState(
        position=rotation.T @ position_delta,
        rotation=rotation.T @ state.rotation,
        linear_velocity=relative_velocity,
        angular_velocity=angular_velocity,
        timestamp=state.timestamp,
    )


def force_to_world(force: np.ndarray, frame: ObjectState) -> np.ndarray:
    """Convert a force or 6D wrench expressed in a local frame back into world coordinates."""
    arr = np.asarray(force, dtype=float).flatten()
    if len(arr) == 6:
        w_world = np.zeros(6)
        w_world[:3] = frame.rotation @ arr[:3]
        w_world[3:] = frame.rotation @ arr[3:]
        return w_world
    return frame.rotation @ arr[:3]

