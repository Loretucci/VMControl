"""MuJoCo Virtual Model Control (VMC) Library."""

# 1. Physical Components
from .components.base import VMCComponent
from .components.storage import (
    LinearSpring,
    TanhSpring,
    ReLUSpring,
    GaussianSpring,
    RotationalSpring,
    RotationalTanhSpring,
)
from .components.damping import LinearDamper, TanhDamper, RotationalDamper, RotationalTanhDamper
from .components.joint_limits import JointLimitSprings, add_joint_limit_springs

# 2. Core VMC Abstractions
from .core.frames import FrameReference, force_to_world, transform_state
from .core.state import (
    ObjectState,
    StateProvider,
    MuJoCoBody,
    MuJoCoMocap,
    MuJoCoSite,
    StaticObject,
)
from .core.mechanisms import VirtualConnection, VirtualMechanism


# 3. Utilities & Bridges
from .utils.slider import VirtualSlider, TraversalOrder, project_point_onto_segment
from .utils.sync import RobotStateSynchronizer
try:
    from .utils.ros import (
        RobotStateSubscriber,
        RobotStatePublisher,
        RobotTorquePublisher,
        RobotROSBridge,
    )
except ImportError:
    pass
from .utils.env import (
    load_env,
    sync_custom_envs,
    get_custom_env_path,
    resolve_menagerie_path,
)
from .utils.visuals import (
    draw_sphere,
    draw_capsule_line,
    draw_spring_damper,
    render_mechanism_springs,
)

__all__ = [
    # Components
    "VMCComponent",
    "LinearSpring",
    "TanhSpring",
    "ReLUSpring",
    "GaussianSpring",
    "RotationalSpring",
    "RotationalTanhSpring",
    "LinearDamper",
    "TanhDamper",
    "RotationalDamper",
    "RotationalTanhDamper",
    "JointLimitSprings",
    "add_joint_limit_springs",
    # Core
    "FrameReference",
    "force_to_world",
    "transform_state",
    "ObjectState",
    "StateProvider",
    "MuJoCoBody",
    "MuJoCoMocap",
    "MuJoCoSite",
    "StaticObject",
    "VirtualMechanism",
    "VirtualConnection",

    # Utilities
    "VirtualSlider",
    "TraversalOrder",
    "project_point_onto_segment",
    "RobotStateSynchronizer",
    "RobotStateSubscriber",
    "RobotStatePublisher",
    "RobotTorquePublisher",
    "RobotROSBridge",
    "load_env",
    "sync_custom_envs",
    "get_custom_env_path",
    "resolve_menagerie_path",
    "draw_sphere",
    "draw_capsule_line",
    "draw_spring_damper",
    "render_mechanism_springs",
]