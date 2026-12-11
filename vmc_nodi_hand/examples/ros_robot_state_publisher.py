#!/usr/bin/env python3
"""ROS 2 Node for publishing Franka FR3 joint states to simulate real-robot telemetry.

Publishes to:
  - /robot/joint_states (sensor_msgs/msg/JointState)
  - /robot/set_joint_state (std_msgs/msg/Float64MultiArray)

Usage:
  # Publish a single discrete target pose:
  python3 examples/ros_robot_state_publisher.py --pose reach

  # Continuously stream real-time joint motions:
  python3 examples/ros_robot_state_publisher.py --dynamic
"""

import argparse
import math
from pathlib import Path
import sys
import time

# Ensure project root is in sys.path
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64MultiArray
    from mujoco_vmc.utils.ros import make_realtime_qos
except ImportError:
    print("[ERROR] rclpy and sensor_msgs are required to run this ROS 2 publisher.")
    print("        Source your ROS 2 environment first (e.g. source /opt/ros/humble/setup.bash).")
    exit(1)


POSES = {
    "home": [0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853],
    "reach": [0.35, -0.25, 0.15, -1.20, 0.30, 1.35, -0.40],
    "lift": [0.0, -0.60, 0.0, -2.10, 0.0, 1.50, 0.0],
    "wave": [-0.45, 0.20, -0.20, -1.40, -0.25, 1.60, 0.20],
}


class RobotStatePublisher(Node):

    def __init__(self, topic: str = "/robot/joint_states", arr_topic: str = "/robot/set_joint_state", pose: str = "home", dynamic: bool = False, rate_hz: float = 30.0, reliable: bool = False):
        super().__init__("fr3_state_publisher")
        qos = make_realtime_qos(depth=1, reliable=reliable)
        self.js_pub = self.create_publisher(JointState, topic, qos)
        self.arr_pub = self.create_publisher(Float64MultiArray, arr_topic, qos)
        self.dynamic = dynamic
        self.base_qpos = list(POSES.get(pose, POSES["home"]))
        self.joint_names = [f"fr3_joint{i+1}" for i in range(7)]
        self.timer = self.create_timer(1.0 / rate_hz, self.timer_callback)
        self.start_time = time.time()

        self.get_logger().info(
            f"Robot state publisher active on '{topic}' and '{arr_topic}' (pose={pose}, dynamic={dynamic}, rate={rate_hz}Hz, qos={'reliable' if reliable else 'best_effort'})"
        )

    def timer_callback(self):
        t = time.time() - self.start_time
        qpos = list(self.base_qpos)
        qvel = [0.0] * 7

        if self.dynamic:
            # Smooth dynamic sinusoidal joint trajectory
            qpos[0] += 0.40 * math.sin(1.2 * t)
            qpos[3] += 0.25 * math.cos(0.9 * t)
            qpos[5] += 0.20 * math.sin(1.5 * t)
            qvel[0] = 0.40 * 1.2 * math.cos(1.2 * t)
            qvel[3] = -0.25 * 0.9 * math.sin(0.9 * t)
            qvel[5] = 0.20 * 1.5 * math.cos(1.5 * t)

        # 1. Publish standard sensor_msgs/JointState
        js_msg = JointState()
        js_msg.header.stamp = self.get_clock().now().to_msg()
        js_msg.name = self.joint_names
        js_msg.position = [float(p) for p in qpos]
        js_msg.velocity = [float(v) for v in qvel]
        self.js_pub.publish(js_msg)

        # 2. Publish Float64MultiArray for convenient generic CLI use
        arr_msg = Float64MultiArray()
        arr_msg.data = [float(p) for p in qpos] + [float(v) for v in qvel]
        self.arr_pub.publish(arr_msg)


def main():
    parser = argparse.ArgumentParser(description="Publish real-robot joint states to MuJoCo")
    parser.add_argument("--topic", type=str, default="/robot/joint_states", help="JointState topic (default: /robot/joint_states)")
    parser.add_argument("--arr-topic", type=str, default="/robot/set_joint_state", help="Float64MultiArray topic (default: /robot/set_joint_state)")
    parser.add_argument("--pose", type=str, choices=list(POSES.keys()), default="home", help="Static target pose")
    parser.add_argument("--dynamic", action="store_true", help="Continuously stream dynamic joint motion")
    parser.add_argument("--rate", type=float, default=30.0, help="Publish rate in Hz (default: 30)")
    parser.add_argument("--reliable", action="store_true", help="Use reliable QoS instead of best-effort")
    args = parser.parse_args()

    rclpy.init()
    node = RobotStatePublisher(
        topic=args.topic,
        arr_topic=args.arr_topic,
        pose=args.pose,
        dynamic=args.dynamic,
        rate_hz=args.rate,
        reliable=args.reliable,
    )

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

