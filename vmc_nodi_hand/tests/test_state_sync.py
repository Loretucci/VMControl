import mujoco
import numpy as np
import pytest

from mujoco_vmc import RobotStateSynchronizer


def test_robot_state_synchronizer_initialization() -> None:
    model = mujoco.MjModel.from_xml_path("mujoco_menagerie/franka_fr3/scene_robot_and_masses.xml")
    sync = RobotStateSynchronizer(model)

    assert sync.num_joints == 7
    assert len(sync.qpos_indices) == 7
    assert len(sync.qvel_indices) == 7
    assert sync.joint_names == [f"fr3_joint{i+1}" for i in range(7)]


def test_selective_state_reset_preserves_dynamic_masses() -> None:
    model = mujoco.MjModel.from_xml_path("mujoco_menagerie/franka_fr3/scene_robot_and_masses.xml")
    data = mujoco.MjData(model)
    sync = RobotStateSynchronizer(model)

    # Initial states: give pendulum an initial deflection angle so it swings
    data.qpos[14] = 0.5
    initial_qpos = data.qpos.copy()
    initial_qvel = data.qvel.copy()

    # Step simulation 100 times to let the dynamic sphere and pendulum move
    for _ in range(100):
        mujoco.mj_step(model, data)

    # Record the dynamic masses' state (indices 7 to 15)
    sphere_qpos = data.qpos[7:14].copy()
    sphere_qvel = data.qvel[7:13].copy()
    pendulum_qpos = data.qpos[14].copy()
    pendulum_qvel = data.qvel[13].copy()

    # The masses should have moved from initial
    assert not np.allclose(sphere_qpos, initial_qpos[7:14])
    assert not np.allclose(pendulum_qpos, initial_qpos[14])

    # Now selectively inject a completely new robot pose (simulating ROS real-robot update)
    new_robot_qpos = np.array([0.2, -0.3, 0.4, -1.1, 0.2, 1.3, -0.6])
    new_robot_qvel = np.array([0.05, -0.05, 0.0, 0.1, 0.0, -0.1, 0.0])

    sync.set_state(data, new_robot_qpos, new_robot_qvel, forward=True)

    # 1. Verify robot state was reset
    current_robot_qpos, current_robot_qvel = sync.get_state(data)
    assert np.allclose(current_robot_qpos, new_robot_qpos)
    assert np.allclose(current_robot_qvel, new_robot_qvel)

    # 2. Verify dynamic masses were COMPLETELY UNTOUCHED
    assert np.allclose(data.qpos[7:14], sphere_qpos)
    assert np.allclose(data.qvel[7:13], sphere_qvel)
    assert np.allclose(data.qpos[14], pendulum_qpos)
    assert np.allclose(data.qvel[13], pendulum_qvel)

    # 3. Verify that physical simulation continues from the exact state
    mujoco.mj_step(model, data)
    assert not np.allclose(data.qpos[7:14], sphere_qpos)  # Sphere continued moving


def test_invalid_dimension_raises_error() -> None:
    model = mujoco.MjModel.from_xml_path("mujoco_menagerie/franka_fr3/scene_robot_and_masses.xml")
    data = mujoco.MjData(model)
    sync = RobotStateSynchronizer(model)

    with pytest.raises(ValueError, match="Expected 7 joint positions"):
        sync.set_state(data, [0.0, 1.0, 2.0])  # Only 3 positions instead of 7

    with pytest.raises(ValueError, match="Expected 7 joint velocities"):
        sync.set_state(data, [0.0] * 7, qvel=[0.0] * 4)  # 4 velocities instead of 7
