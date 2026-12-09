import mujoco
import pytest

from mujoco_vmc import load_env, sync_custom_envs


def test_load_all_custom_environments():
    """Test that all packaged custom environments load cleanly."""
    m_wp = load_env("scene_waypoints.xml")
    assert m_wp.nbody >= 10
    assert m_wp.nmocap >= 2

    m_masses = load_env("scene_robot_and_masses.xml")
    assert m_masses.nbody >= 10
    assert m_masses.nq >= 14

    m_mocap = load_env("scene_mocap.xml")
    assert m_mocap.nbody >= 10
    assert m_mocap.nmocap >= 2


def test_load_env_nonexistent_raises_error():
    with pytest.raises(FileNotFoundError):
        load_env("nonexistent_scene_xyz.xml")

