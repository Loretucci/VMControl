"""ROS 2 publishers, subscribers, and bridges for MuJoCo Virtual Model Control."""

from __future__ import annotations

import atexit
import threading
from typing import Any, Sequence
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from .sync import RobotStateSynchronizer


def make_realtime_qos(depth: int = 1, reliable: bool = False) -> QoSProfile:
    """Creates a real-time QoS profile suitable for 1 kHz robot control.

    Args:
        depth: Queue depth (default 1 to keep only the freshest sample).
        reliable: If True, uses RELIABLE; if False (default), uses BEST_EFFORT.
    """
    return QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=depth,
        reliability=ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.VOLATILE,
    )


class RobotStateSubscriber:
    """Subscribes to real-robot joint states from ROS 2."""

    def __init__(
        self,
        node: Node | None = None,
        topic: str = "/robot/joint_states",
        joint_names: Sequence[str] | None = None,
        num_joints: int | None = None,
        qos_profile: QoSProfile | int | None = None,
        reliable: bool = False,
    ) -> None:
        self.topic = topic
        self.joint_names = list(joint_names) if joint_names is not None else None
        if self.joint_names is not None:
            self.num_joints = len(self.joint_names)
        elif num_joints is not None:
            self.num_joints = int(num_joints)
        else:
            self.num_joints = 7

        if qos_profile is None:
            self.qos_profile = make_realtime_qos(depth=1, reliable=reliable)
        elif isinstance(qos_profile, int):
            self.qos_profile = make_realtime_qos(depth=qos_profile, reliable=reliable)
        else:
            self.qos_profile = qos_profile

        self._lock = threading.Lock()
        self._new_state_event = threading.Event()
        self.latest_qpos: np.ndarray | None = None
        self.latest_qvel: np.ndarray | None = None
        self.new_data_available = False

        if node is not None:
            self._setup_subscribers(node)

    def _setup_subscribers(self, node: Node) -> None:
        def _joint_state_cb(msg: JointState) -> None:
            with self._lock:
                if self.joint_names is not None:
                    if not msg.name:
                        raise ValueError(
                            f"Received JointState message without joint names, but expected joints: {self.joint_names}"
                        )
                    missing = [name for name in self.joint_names if name not in msg.name]
                    if missing:
                        raise ValueError(
                            f"JointState message is missing required joint(s): {missing}. "
                            f"Expected: {self.joint_names}, received: {list(msg.name)}"
                        )
                    idx = [msg.name.index(name) for name in self.joint_names]
                    self.latest_qpos = np.array([msg.position[i] for i in idx], dtype=float)
                    if msg.velocity and len(msg.velocity) > max(idx):
                        self.latest_qvel = np.array([msg.velocity[i] for i in idx], dtype=float)
                    else:
                        self.latest_qvel = np.zeros(self.num_joints, dtype=float)
                    self.new_data_available = True
                    self._new_state_event.set()
                else:
                    if len(msg.position) < self.num_joints:
                        raise ValueError(
                            f"Received JointState message with {len(msg.position)} positions, "
                            f"but expected at least {self.num_joints} joints."
                        )
                    self.latest_qpos = np.array(msg.position[: self.num_joints], dtype=float)
                    if len(msg.velocity) >= self.num_joints:
                        self.latest_qvel = np.array(msg.velocity[: self.num_joints], dtype=float)
                    else:
                        self.latest_qvel = np.zeros(self.num_joints, dtype=float)
                    self.new_data_available = True
                    self._new_state_event.set()

        node.create_subscription(JointState, self.topic, _joint_state_cb, self.qos_profile)

    def get_latest_state(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Returns (qpos, qvel) if a new state arrived since the last call, else (None, None)."""
        with self._lock:
            if not self.new_data_available:
                return None, None
            self.new_data_available = False
            self._new_state_event.clear()
            return self.latest_qpos.copy(), (self.latest_qvel.copy() if self.latest_qvel is not None else None)

    def wait_for_new_state(self, timeout: float = 0.05) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Waits up to timeout seconds for a fresh state packet to arrive."""
        if self._new_state_event.wait(timeout=timeout):
            return self.get_latest_state()
        return None, None


class RobotStatePublisher:
    """Publishes MuJoCo robot joint state to ROS 2 as sensor_msgs/msg/JointState."""

    def __init__(
        self,
        node: Node | None = None,
        joint_names: Sequence[str] | None = None,
        topic: str = "/mujoco/robot/joint_states",
        qos_profile: QoSProfile | int | None = None,
        reliable: bool = False,
    ) -> None:
        self.topic = topic
        self.joint_names = list(joint_names or [])
        self._node = node
        self._pub = None

        if qos_profile is None:
            self.qos_profile = make_realtime_qos(depth=1, reliable=reliable)
        elif isinstance(qos_profile, int):
            self.qos_profile = make_realtime_qos(depth=qos_profile, reliable=reliable)
        else:
            self.qos_profile = qos_profile

        if node is not None:
            self._pub = node.create_publisher(JointState, self.topic, self.qos_profile)

    def publish(
        self,
        qpos: Sequence[float] | np.ndarray,
        qvel: Sequence[float] | np.ndarray | None = None,
        effort: Sequence[float] | np.ndarray | None = None,
    ) -> None:
        """Publishes the robot joint state."""
        if self._pub is None:
            return

        msg = JointState()
        if self._node is not None:
            msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.name = self.joint_names
        msg.position = [float(p) for p in qpos]
        if qvel is not None:
            msg.velocity = [float(v) for v in qvel]
        if effort is not None:
            msg.effort = [float(e) for e in effort]
        self._pub.publish(msg)


class RobotTorquePublisher:
    """Publishes computed robot joint torques to ROS 2 as std_msgs/msg/Float64MultiArray."""

    def __init__(
        self,
        node: Node | None = None,
        topic: str = "/mujoco/robot/torques",
        qos_profile: QoSProfile | int | None = None,
        reliable: bool = False,
    ) -> None:
        self.topic = topic
        self._pub = None

        if qos_profile is None:
            self.qos_profile = make_realtime_qos(depth=1, reliable=reliable)
        elif isinstance(qos_profile, int):
            self.qos_profile = make_realtime_qos(depth=qos_profile, reliable=reliable)
        else:
            self.qos_profile = qos_profile

        if node is not None:
            self._pub = node.create_publisher(Float64MultiArray, self.topic, self.qos_profile)

    def publish(self, torques: Sequence[float] | np.ndarray) -> None:
        """Publishes a list or array of joint torques."""
        if self._pub is None:
            return

        msg = Float64MultiArray()
        msg.data = [float(t) for t in torques]
        self._pub.publish(msg)


class RobotROSBridge:
    """Unified bridge managing core ROS 2 robot telemetry: state subscription, state publishing, and torque publishing.

    Runs ROS 2 executor on a background daemon thread so the MuJoCo simulation loop remains unblocked.
    """

    def __init__(
        self,
        synchronizer: RobotStateSynchronizer | Sequence[str] | None = None,
        joint_names: Sequence[str] | None = None,
        sub_topic: str | None = None,
        pub_state_topic: str | None = None,
        pub_torque_topic: str | None = None,
        pub_rate_hz: float = 0.0,
        node_name: str = "mujoco_robot_bridge",
        reliable: bool = False,
    ) -> None:
        self._synchronizer: RobotStateSynchronizer | None = None
        if isinstance(synchronizer, RobotStateSynchronizer):
            self._synchronizer = synchronizer
            self.joint_names = list(joint_names) if joint_names is not None else list(synchronizer.joint_names)
        elif synchronizer is not None:
            self.joint_names = list(synchronizer)
        elif joint_names is not None:
            self.joint_names = list(joint_names)
        else:
            self.joint_names = []

        self.num_joints = len(self.joint_names)
        self.sub_topic = sub_topic
        self.pub_state_topic = pub_state_topic
        self.pub_torque_topic = pub_torque_topic
        self.pub_rate_hz = float(pub_rate_hz)
        self.node_name = node_name
        self.reliable = reliable

        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._running = False
        self._node: Node | None = None

        self.subscriber: RobotStateSubscriber | None = None
        self.state_publisher: RobotStatePublisher | None = None
        self.torque_publisher: RobotTorquePublisher | None = None

        self._state_buffer: tuple[np.ndarray, np.ndarray, np.ndarray | None] | None = None
        self._torque_buffer: np.ndarray | None = None

    @property
    def synchronizer(self) -> RobotStateSynchronizer | None:
        return self._synchronizer

    @synchronizer.setter
    def synchronizer(self, sync: RobotStateSynchronizer | None) -> None:
        self._synchronizer = sync
        if sync is not None:
            self.joint_names = list(sync.joint_names)
            self.num_joints = len(self.joint_names)
            if self.subscriber is not None:
                self.subscriber.joint_names = self.joint_names
                self.subscriber.num_joints = self.num_joints
            if self.state_publisher is not None:
                self.state_publisher.joint_names = self.joint_names

    @property
    def node(self) -> Node | None:
        """Returns the underlying ROS 2 node once started."""
        return self._node

    def start(self) -> None:
        """Starts the ROS 2 node and spin thread."""
        started_event = threading.Event()

        def _spin():
            rclpy.init()
            node = Node(self.node_name)
            self._node = node

            # Setup state subscriber with depth 1
            if self.sub_topic:
                self.subscriber = RobotStateSubscriber(
                    node,
                    topic=self.sub_topic,
                    joint_names=self.joint_names if self.joint_names else None,
                    num_joints=self.num_joints if self.num_joints > 0 else 7,
                    reliable=self.reliable,
                )
                print(f"[ROS2 Bridge] Subscribed to real robot states on: {self.sub_topic} (depth=1, {'RELIABLE' if self.reliable else 'BEST_EFFORT'})")

            # Setup publishers with depth 1
            if self.pub_state_topic:
                self.state_publisher = RobotStatePublisher(
                    node,
                    joint_names=self.joint_names,
                    topic=self.pub_state_topic,
                    reliable=self.reliable,
                )
                print(f"[ROS2 Bridge] Publishing MuJoCo robot state on: {self.pub_state_topic} (depth=1)")

            if self.pub_torque_topic:
                self.torque_publisher = RobotTorquePublisher(
                    node,
                    topic=self.pub_torque_topic,
                    reliable=self.reliable,
                )
                print(f"[ROS2 Bridge] Publishing computed torques on: {self.pub_torque_topic} (depth=1, {'RELIABLE' if self.reliable else 'BEST_EFFORT'})")

            # Optional timer for rate-paced publishing (if pub_rate_hz > 0)
            if self.pub_rate_hz > 0 and (self.pub_state_topic or self.pub_torque_topic):
                def _timer_cb():
                    with self._lock:
                        state_data = self._state_buffer
                        torque_data = self._torque_buffer

                    if self.state_publisher and state_data is not None:
                        qpos, qvel, effort = state_data
                        self.state_publisher.publish(qpos, qvel, effort)

                    if self.torque_publisher and torque_data is not None:
                        self.torque_publisher.publish(torque_data)

                node.create_timer(1.0 / self.pub_rate_hz, _timer_cb)

            self._running = True
            started_event.set()
            try:
                rclpy.spin(node)
            except Exception:
                pass
            finally:
                try:
                    node.destroy_node()
                except Exception:
                    pass
                try:
                    if rclpy.ok():
                        rclpy.shutdown()
                except Exception:
                    pass
                self._running = False

        self._thread = threading.Thread(target=_spin, daemon=True)
        self._thread.start()
        started_event.wait(timeout=2.0)
        atexit.register(self.stop)

    def stop(self) -> None:
        """Stops the ROS 2 background thread cleanly."""
        if not self._running:
            return
        if rclpy.ok():
            try:
                rclpy.shutdown()
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._running = False

    def get_latest_state(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Returns latest (qpos, qvel) from subscriber, or (None, None)."""
        if self.subscriber is None:
            return None, None
        return self.subscriber.get_latest_state()

    def wait_for_new_state(self, timeout: float = 0.05) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Waits up to timeout seconds for a fresh state packet to arrive."""
        if self.subscriber is None:
            return None, None
        return self.subscriber.wait_for_new_state(timeout=timeout)

    def apply_incoming_state(self, data: Any, forward: bool = True) -> bool:
        """Checks for new state and injects it via synchronizer.

        Returns True if a new state was applied, False otherwise.
        """
        if self.synchronizer is None:
            raise RuntimeError("Cannot apply_incoming_state without a RobotStateSynchronizer.")

        new_qpos, new_qvel = self.get_latest_state()
        if new_qpos is not None:
            self.synchronizer.set_state(data, new_qpos, new_qvel, forward=forward)
            return True
        return False

    def publish_now(
        self,
        data: Any,
        torques: Sequence[float] | np.ndarray | None = None,
    ) -> None:
        """Publishes state and torques immediately with zero latency (ideal for 1 kHz lockstep)."""
        if self.state_publisher and self.pub_state_topic:
            if self.synchronizer is not None:
                qpos, qvel = self.synchronizer.get_state(data)
            else:
                qpos = np.array(data.qpos[: self.num_joints], dtype=float)
                qvel = np.array(data.qvel[: self.num_joints], dtype=float)
            self.state_publisher.publish(qpos, qvel)

        if self.torque_publisher and self.pub_torque_topic and torques is not None:
            self.torque_publisher.publish(torques)

    def publish(
        self,
        data: Any,
        torques: Sequence[float] | np.ndarray | None = None,
    ) -> None:
        """Buffers current MuJoCo state and torques for rate-paced ROS 2 publishing (if pub_rate_hz > 0).

        If pub_rate_hz <= 0, automatically falls back to publish_now().
        """
        if self.pub_rate_hz <= 0:
            self.publish_now(data, torques=torques)
            return

        if not self.pub_state_topic and not self.pub_torque_topic:
            return

        qpos: np.ndarray | None = None
        qvel: np.ndarray | None = None
        if self.pub_state_topic:
            if self.synchronizer is not None:
                qpos, qvel = self.synchronizer.get_state(data)
            else:
                qpos = np.array(data.qpos[: self.num_joints], dtype=float)
                qvel = np.array(data.qvel[: self.num_joints], dtype=float)

        torque_arr: np.ndarray | None = None
        if self.pub_torque_topic:
            if torques is not None:
                torque_arr = np.asarray(torques, dtype=float).flatten()
            elif self.synchronizer is not None:
                torque_arr = np.array([data.qfrc_applied[adr] for adr in self.synchronizer.qvel_indices], dtype=float)
            else:
                torque_arr = np.zeros(self.num_joints, dtype=float)

        with self._lock:
            if qpos is not None and qvel is not None:
                self._state_buffer = (qpos.copy(), qvel.copy(), torque_arr.copy() if torque_arr is not None else None)
            if torque_arr is not None:
                self._torque_buffer = torque_arr.copy()
