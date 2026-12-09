import numpy as np
import pytest

from mujoco_vmc import (
    FrameReference,
    ObjectState,
    RotationalDamper,
    RotationalSpring,
    RotationalTanhSpring,
    StaticObject,
    VirtualConnection,
    VirtualMechanism,
)


def test_rotational_spring_linear():
    # 90 degrees around Z axis: source = I, target = RotZ(pi/2)
    source = ObjectState([0, 0, 0], rotation=np.eye(3))
    rot_z_90 = np.array([
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    target = ObjectState([0, 0, 0], rotation=rot_z_90)

    spring = RotationalSpring(stiffness=10.0)
    torque = spring.compute_force(source, target)
    # Expected torque = [0, 0, 10.0 * pi / 2]
    expected_torque = np.array([0.0, 0.0, 10.0 * np.pi / 2.0])
    assert np.allclose(torque, expected_torque, atol=1e-5)


def test_rotational_tanh_spring_saturation():
    source = ObjectState([0, 0, 0], rotation=np.eye(3))
    rot_z_90 = np.array([
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    target = ObjectState([0, 0, 0], rotation=rot_z_90)

    spring = RotationalTanhSpring(stiffness=100.0, max_torque=5.0)
    torque = spring.compute_force(source, target)
    # Torque along Z should be close to 5.0 (saturated)
    assert np.isclose(torque[2], 5.0, atol=1e-2)
    assert np.allclose(torque[:2], [0.0, 0.0])


def test_rotational_damper():
    source = ObjectState([0, 0, 0], angular_velocity=[0.0, 0.0, 1.0])
    target = ObjectState([0, 0, 0], angular_velocity=[0.0, 0.0, 3.0])

    damper = RotationalDamper(damping=4.0)
    torque = damper.compute_force(source, target)
    assert np.allclose(torque, [0.0, 0.0, 8.0])


def test_one_way_forces():
    source = StaticObject(ObjectState([0, 0, 0]), "source")
    target = StaticObject(ObjectState([1, 0, 0]), "target")
    from mujoco_vmc import LinearSpring

    # 1. Bidirectional (default)
    conn = VirtualConnection(source, target, [LinearSpring(10.0)])
    mechanism = VirtualMechanism([conn])
    forces = mechanism.compute_forces(None, None)
    assert np.allclose(forces[source], [10.0, 0.0, 0.0])
    assert np.allclose(forces[target], [-10.0, 0.0, 0.0])

    # 2. Source only (apply_to_target = False)
    conn.apply_to_target = False
    forces = mechanism.compute_forces(None, None)
    assert np.allclose(forces[source], [10.0, 0.0, 0.0])
    assert target not in forces

    # 3. Target only (apply_to_source = False)
    conn.apply_to_source = False
    conn.apply_to_target = True
    forces = mechanism.compute_forces(None, None)
    assert source not in forces
    assert np.allclose(forces[target], [-10.0, 0.0, 0.0])


def test_combined_translational_and_rotational_connection():
    source = StaticObject(ObjectState([0, 0, 0], rotation=np.eye(3)), "source")
    rot_z_90 = np.array([
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    target = StaticObject(ObjectState([1, 0, 0], rotation=rot_z_90), "target")

    from mujoco_vmc import LinearSpring
    conn = VirtualConnection(
        source,
        target,
        [LinearSpring(10.0), RotationalSpring(5.0)],
    )
    mechanism = VirtualMechanism([conn])
    forces = mechanism.compute_forces(None, None)

    # 6D wrench: [:3] is force, [3:] is torque
    assert len(forces[source]) == 6
    assert np.allclose(forces[source][:3], [10.0, 0.0, 0.0])
    assert np.allclose(forces[source][3:], [0.0, 0.0, 5.0 * np.pi / 2.0], atol=1e-5)
    assert np.allclose(forces[target][:3], [-10.0, 0.0, 0.0])
    assert np.allclose(forces[target][3:], [0.0, 0.0, -5.0 * np.pi / 2.0], atol=1e-5)

