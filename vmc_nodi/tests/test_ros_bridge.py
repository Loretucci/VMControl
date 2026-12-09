from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import mujoco
import numpy as np
import pytest

from mujoco_vmc import (
    RobotROSBridge,
    RobotStatePublisher,
    RobotStateSubscriber,
    RobotStateSynchronizer,
    RobotTorquePublisher,
)
import mujoco_vmc.utils.ros as ros_module


# Mock message classes to test ROS 2 logic even without ROS 2 installed
class MockHeader:
    def __init__(self):
        self.stamp = None


class MockJointState:
    def __init__(self):
        self.header = MockHeader()
        self.name = []
        self.position = []
        self.velocity = []
        self.effort = []



class MockFloat64MultiArray:
    def __init__(self):
        self.data = []


@pytest.fixture
def mock_ros2():
    """Mock ROS 2 components inside mujoco_vmc.ros."""
    mock_node = MagicMock()
    mock_node.get_clock.return_value.now.return_value.to_msg.return_value = "mock_stamp"

    with patch.object(ros_module, "JointState", MockJointState), \
         patch.object(ros_module, "Float64MultiArray", MockFloat64MultiArray):
        yield mock_node


def test_robot_state_subscriber_callbacks(mock_ros2):
    """Test that RobotStateSubscriber correctly stores, reorders, and validates incoming joint states."""
    mock_node = mock_ros2
    subscriptions = {}

    def fake_create_sub(msg_type, topic, cb, qos):
        subscriptions[topic] = cb
        return MagicMock()

    mock_node.create_subscription.side_effect = fake_create_sub

    joint_names = [f"custom_joint_{i}" for i in range(1, 8)]
    sub = RobotStateSubscriber(node=mock_node, topic="/robot/joint_states", joint_names=joint_names)

    # Initial state should be empty
    qpos, qvel = sub.get_latest_state()
    assert qpos is None
    assert qvel is None

    # Only one subscription created on the JointState topic
    assert "/robot/joint_states" in subscriptions
    assert "/robot/set_joint_state" not in subscriptions

    # Trigger JointState callback with scrambled joint name order
    js_msg = MockJointState()
    # Reverse the order in the message
    js_msg.name = list(reversed(joint_names))
    js_msg.position = [0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
    js_msg.velocity = [0.07, 0.06, 0.05, 0.04, 0.03, 0.02, 0.01]
    subscriptions["/robot/joint_states"](js_msg)

    # Should be correctly reordered to match joint_names [custom_joint_1 ... custom_joint_7]
    qpos, qvel = sub.get_latest_state()
    assert np.allclose(qpos, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    assert np.allclose(qvel, [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07])

    # Calling again should return None (new_data_available consumed)
    qpos2, qvel2 = sub.get_latest_state()
    assert qpos2 is None
    assert qvel2 is None

    # Test error when joint name in message does not match user-specified joint names
    bad_msg = MockJointState()
    bad_msg.name = ["wrong_joint_name"] * 7
    bad_msg.position = [0.0] * 7
    with pytest.raises(ValueError, match="missing required joint"):
        subscriptions["/robot/joint_states"](bad_msg)


def test_robot_state_publisher(mock_ros2):
    """Test that RobotStatePublisher formats and publishes sensor_msgs/JointState messages."""
    mock_node = mock_ros2
    mock_pub = MagicMock()
    mock_node.create_publisher.return_value = mock_pub

    joint_names = [f"joint_{i}" for i in range(7)]
    pub = RobotStatePublisher(node=mock_node, joint_names=joint_names, topic="/mujoco/robot/joint_states")

    mock_node.create_publisher.assert_called_once_with(MockJointState, "/mujoco/robot/joint_states", 10)

    qpos = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7]
    qvel = [0.0] * 7
    effort = [1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]

    pub.publish(qpos=qpos, qvel=qvel, effort=effort)

    mock_pub.publish.assert_called_once()
    sent_msg = mock_pub.publish.call_args[0][0]
    assert sent_msg.name == joint_names
    assert np.allclose(sent_msg.position, qpos)
    assert np.allclose(sent_msg.velocity, qvel)
    assert np.allclose(sent_msg.effort, effort)


def test_robot_torque_publisher(mock_ros2):
    """Test that RobotTorquePublisher formats and publishes Float64MultiArray messages."""
    mock_node = mock_ros2
    mock_pub = MagicMock()
    mock_node.create_publisher.return_value = mock_pub

    pub = RobotTorquePublisher(node=mock_node, topic="/mujoco/robot/torques")
    mock_node.create_publisher.assert_called_once_with(MockFloat64MultiArray, "/mujoco/robot/torques", 10)

    torques = [10.0, -5.5, 3.2, 0.0, 1.1, -2.2, 4.4]
    pub.publish(torques)

    mock_pub.publish.assert_called_once()
    sent_msg = mock_pub.publish.call_args[0][0]
    assert np.allclose(sent_msg.data, torques)


def test_robot_ros_bridge_buffer_and_publish():
    """Test RobotROSBridge buffering and direct synchronizer integration."""
    model = mujoco.MjModel.from_xml_path("mujoco_menagerie/franka_fr3/scene_robot_and_masses.xml")
    data = mujoco.MjData(model)
    sync = RobotStateSynchronizer(model)

    bridge = RobotROSBridge(
        synchronizer=sync,
        sub_topic="/robot/joint_states",
        pub_state_topic="/mujoco/robot/joint_states",
        pub_torque_topic="/mujoco/robot/torques",
    )

    # Initial state
    robot_qpos = np.array([0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7])
    robot_qvel = np.array([0.01, -0.01, 0.02, -0.02, 0.03, -0.03, 0.04])
    sync.set_state(data, robot_qpos, robot_qvel, forward=True)

    applied_torques = np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.5, 0.25])
    bridge.publish(data, torques=applied_torques)

    # Check buffers
    assert bridge._state_buffer is not None
    buffered_qpos, buffered_qvel, buffered_effort = bridge._state_buffer
    assert np.allclose(buffered_qpos, robot_qpos)
    assert np.allclose(buffered_qvel, robot_qvel)
    assert np.allclose(buffered_effort, applied_torques)

    assert bridge._torque_buffer is not None
    assert np.allclose(bridge._torque_buffer, applied_torques)


def test_robot_ros_bridge_apply_incoming_state():
    """Test RobotROSBridge apply_incoming_state injecting new robot pose."""
    model = mujoco.MjModel.from_xml_path("mujoco_menagerie/franka_fr3/scene_robot_and_masses.xml")
    data = mujoco.MjData(model)
    sync = RobotStateSynchronizer(model)

    bridge = RobotROSBridge(synchronizer=sync)

    # Without subscriber, apply_incoming_state returns False
    assert not bridge.apply_incoming_state(data)

    # Create dummy subscriber with data
    dummy_sub = MagicMock()
    incoming_qpos = np.array([0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5])
    incoming_qvel = np.zeros(7)
    dummy_sub.get_latest_state.return_value = (incoming_qpos, incoming_qvel)
    bridge.subscriber = dummy_sub

    applied = bridge.apply_incoming_state(data)
    assert applied is True

    # Verify synchronizer set state
    cur_qpos, cur_qvel = sync.get_state(data)
    assert np.allclose(cur_qpos, incoming_qpos)
    assert np.allclose(cur_qvel, incoming_qvel)

    # When no new state arrived
    dummy_sub.get_latest_state.return_value = (None, None)
    applied_again = bridge.apply_incoming_state(data)
    assert applied_again is False

