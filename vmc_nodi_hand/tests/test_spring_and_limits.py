import mujoco
import numpy as np
import pytest

from mujoco_vmc import (
    GaussianSpring,
    JointLimitSprings,
    ObjectState,
    ReLUSpring,
    add_joint_limit_springs,
    resolve_menagerie_path,
)


def test_relu_spring_3d():
    source = ObjectState([0.0, 0.0, 0.0])
    target = ObjectState([0.05, 0.0, 0.0])

    # With threshold 0.1, displacement 0.05 should produce 0 force
    spring = ReLUSpring(stiffness=100.0, threshold=0.1, max_force=20.0)
    f = spring.compute_force(source, target)
    assert np.allclose(f, [0.0, 0.0, 0.0])

    # With displacement 0.15 (penetration 0.05), force = 100 * 0.05 = 5.0
    target_active = ObjectState([0.15, 0.0, 0.0])
    f_active = spring.compute_force(source, target_active)
    assert np.allclose(f_active, [5.0, 0.0, 0.0])

    # With large displacement 0.50 (penetration 0.40), 100 * 0.40 = 40.0 -> clamped to max_force 20.0
    target_large = ObjectState([0.50, 0.0, 0.0])
    f_clamped = spring.compute_force(source, target_large)
    assert np.allclose(f_clamped, [20.0, 0.0, 0.0])


def test_relu_spring_scalar():
    spring = ReLUSpring(stiffness=500.0, threshold=0.0, max_force=50.0)
    assert spring.compute_scalar_force(0.0) == 0.0
    assert np.isclose(spring.compute_scalar_force(0.02), 10.0)
    assert np.isclose(spring.compute_scalar_force(0.20), 50.0)


def test_gaussian_spring_3d():
    sigma = 0.05
    k = 200.0
    spring = GaussianSpring(stiffness=k, sigma=sigma)

    source = ObjectState([0.0, 0.0, 0.0])

    # Zero displacement -> zero force
    f_zero = spring.compute_force(source, ObjectState([0.0, 0.0, 0.0]))
    assert np.allclose(f_zero, [0.0, 0.0, 0.0])

    # At r = sigma, force magnitude is k * sigma * exp(-0.5)
    target_sigma = ObjectState([sigma, 0.0, 0.0])
    f_sigma = spring.compute_force(source, target_sigma)
    expected_peak = k * sigma * np.exp(-0.5)
    assert np.isclose(f_sigma[0], expected_peak, rtol=1e-4)

    # At large distance r = 6 * sigma, force decays towards zero
    target_far = ObjectState([6.0 * sigma, 0.0, 0.0])
    f_far = spring.compute_force(source, target_far)
    assert np.linalg.norm(f_far) < 1e-4


def test_gaussian_spring_potential_energy_gradient():
    sigma = 0.04
    k = 150.0
    spring = GaussianSpring(stiffness=k, sigma=sigma)

    # Attractive potential: F_source = -dU/dx_source = +dU/ddelta
    delta = 0.03
    eps = 1e-6
    u_plus = spring.potential_energy(delta + eps)
    u_minus = spring.potential_energy(delta - eps)
    grad_u = (u_plus - u_minus) / (2.0 * eps)
    analytical_force = spring.compute_scalar_force(delta)
    assert np.isclose(grad_u, analytical_force, rtol=1e-4)


def test_joint_limit_springs():
    menagerie_path = resolve_menagerie_path()
    scene_xml = menagerie_path / "franka_fr3" / "scene.xml"
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    data = mujoco.MjData(model)

    tol = 0.05
    max_tau = 80.0
    barrier = add_joint_limit_springs(model, tolerance=tol, max_torque=max_tau)

    # 1. At nominal home posture, joints should be within range and torques zero
    data.qpos[:7] = [0.0, -0.4, 0.0, -2.1, 0.0, 1.7, 0.78]
    torques_mid = barrier.compute_torques(data)
    assert np.allclose(torques_mid, 0.0)

    # 2. Push joint 0 near upper limit: q_max = 2.7437
    q0_min, q0_max = barrier.limits[0]
    data.qpos[barrier.qpos_indices[0]] = q0_max - (tol / 2.0)  # halfway into buffer
    torques_upper = barrier.compute_torques(data)
    # Restoring torque must be negative (pushing backward into valid range)
    assert torques_upper[0] < -10.0

    # 3. Exactly at limit: should reach max torque
    data.qpos[barrier.qpos_indices[0]] = q0_max
    torques_at_limit = barrier.compute_torques(data)
    assert np.isclose(torques_at_limit[0], -max_tau, rtol=1e-2)

    # 4. Push joint 0 near lower limit: should produce positive torque
    data.qpos[barrier.qpos_indices[0]] = q0_min + (tol / 2.0)
    torques_lower = barrier.compute_torques(data)
    assert torques_lower[0] > 10.0

    # 5. Apply to data.qfrc_applied
    data.qfrc_applied[:] = 0.0
    barrier.apply(model, data)
    assert data.qfrc_applied[barrier.dof_indices[0]] > 10.0
