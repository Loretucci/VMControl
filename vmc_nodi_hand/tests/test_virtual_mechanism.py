import numpy as np
import pytest

from mujoco_vmc import (
    FrameReference,
    LinearDamper,
    LinearSpring,
    ObjectState,
    StaticObject,
    VirtualConnection,
    VirtualMechanism,
)


def test_spring_and_damper_consume_object_states() -> None:
    source = ObjectState([0.0, 0.0, 0.0], linear_velocity=[0.0, 0.0, 0.0])
    target = ObjectState([1.0, 0.0, 0.0], linear_velocity=[2.0, 0.0, 0.0])

    assert np.allclose(LinearSpring(10.0).compute_force(source, target), [10.0, 0.0, 0.0])
    assert np.allclose(LinearDamper(3.0).compute_force(source, target), [6.0, 0.0, 0.0])


def test_local_source_frame_rotates_force_to_world() -> None:
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    source = StaticObject(ObjectState([0, 0, 0], rotation=rotation), "source")
    target = StaticObject(ObjectState([0, 1, 0]), "target")
    connection = VirtualConnection(source, target, [LinearSpring(2.0)], FrameReference.SOURCE)

    assert np.allclose(connection.compute_force(None, None), [0.0, 2.0, 0.0])


def test_missing_velocity_warns_and_uses_zero() -> None:
    source = StaticObject(ObjectState([0, 0, 0]), "source")
    target = StaticObject(ObjectState([0, 0, 0]), "target")
    connection = VirtualConnection(source, target, [LinearDamper(2.0)], name="test")

    with pytest.warns(RuntimeWarning, match=r"test.*no.*velocity"):
        assert np.allclose(connection.compute_force(None, None), np.zeros(3))


def test_connection_can_be_disabled_and_updated() -> None:
    source = StaticObject(ObjectState([0, 0, 0]), "source")
    target = StaticObject(ObjectState([1, 0, 0]), "target")
    spring = LinearSpring(2.0)
    connection = VirtualConnection(source, target, [spring])

    assert np.allclose(connection.compute_force(None, None), [2, 0, 0])
    connection.set_enabled(False)
    assert np.allclose(connection.compute_force(None, None), np.zeros(3))
    connection.set_enabled(True)
    connection.update_components(stiffness=5.0)
    assert np.allclose(connection.compute_force(None, None), [5, 0, 0])


def test_component_can_be_updated_individually_and_mechanism_restores_world_force() -> None:
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    source = StaticObject(ObjectState([0, 0, 0], rotation=rotation), "source")
    target = StaticObject(ObjectState([0, 1, 0]), "target")
    spring = LinearSpring(2.0)
    damper = LinearDamper(3.0)
    connection = VirtualConnection(
        source,
        target,
        [spring, damper],
        frame=FrameReference.SOURCE,
        transform_to_world=False,
    )

    connection.update_component(damper, damping=7.0)
    assert np.allclose(connection.compute_force(None, None), [2.0, 0.0, 0.0])
    forces = VirtualMechanism([connection]).compute_forces(None, None)
    assert np.allclose(forces[source], [0.0, 2.0, 0.0])