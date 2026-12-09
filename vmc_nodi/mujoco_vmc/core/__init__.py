"""Core VMC abstractions (VirtualMechanism, VirtualConnection, frames, and states)."""

from .frames import FrameReference, force_to_world, resolve_frame, transform_state
from .state import (
    ObjectState,
    StateProvider,
    MuJoCoBody,
    MuJoCoMocap,
    MuJoCoSite,
    StaticObject,
)
from .mechanisms import VirtualConnection, VirtualMechanism

__all__ = [
    "FrameReference",
    "force_to_world",
    "resolve_frame",
    "transform_state",
    "ObjectState",
    "StateProvider",
    "MuJoCoBody",
    "MuJoCoMocap",
    "MuJoCoSite",
    "StaticObject",
    "VirtualMechanism",
    "VirtualConnection",
]

