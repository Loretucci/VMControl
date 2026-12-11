#!/usr/bin/env python3
"""ROS 2 Node for publishing dynamic waypoint sphere locations to the Franka FR3 VMC slider.

Usage:
  # Publish a custom set of 4 waypoints:
  python3 examples/ros_waypoint_publisher.py

  # Continuously oscillate waypoint 1 dynamically to test real-time path deformation:
  python3 examples/ros_waypoint_publisher.py --dynamic

Topic:
  /vmc/waypoints (std_msgs/msg/Float64MultiArray)
  Data format: Flattened list of 3D coordinates [x0, y0, z0, x1, y1, z1, ...]
"""

import argparse
import math
import time

try:
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import Float64MultiArray
except ImportError:
    print("[ERROR] rclpy is required to run this ROS 2 publisher.")
    print("        Source your ROS 2 environment first (e.g. source /opt/ros/humble/setup.bash).")
    exit(1)


class WaypointPublisher(Node):

    def __init__(self, topic: str = "/vmc/waypoints", dynamic: bool = False, rate_hz: float = 20.0):
        super().__init__("vmc_waypoint_publisher")
        self.publisher = self.create_publisher(Float64MultiArray, topic, 10)
        self.dynamic = dynamic
        self.timer = self.create_timer(1.0 / rate_hz, self.timer_callback)
        self.start_time = time.time()

        # Base nominal waypoints within the Franka FR3 workspace
        self.base_waypoints = [
            [0.45, -0.20, 0.40],
            [0.55, 0.00, 0.48],
            [0.45, 0.20, 0.38],
            [0.35, 0.00, 0.30],
        ]
        self.get_logger().info(f"Waypoint publisher started on topic: {topic} (dynamic={dynamic})")

    def timer_callback(self):
        msg = Float64MultiArray()
        t = time.time() - self.start_time

        waypoints = [list(pt) for pt in self.base_waypoints]

        if self.dynamic:
            # Dynamically move waypoint 1 on a smooth 3D oscillation
            waypoints[1][0] += 0.08 * math.sin(1.5 * t)
            waypoints[1][1] += 0.08 * math.cos(1.2 * t)
            waypoints[1][2] += 0.04 * math.sin(2.0 * t)

            # Modulate waypoint 2 along Y
            waypoints[2][1] += 0.05 * math.sin(1.0 * t)

        # Flatten list of [x, y, z] to 1D float list
        msg.data = [float(coord) for pt in waypoints for coord in pt]
        self.publisher.publish(msg)


def main():
    parser = argparse.ArgumentParser(description="Publish waypoint spheres for VMC slider")
    parser.add_argument("--topic", type=str, default="/vmc/waypoints", help="ROS 2 topic name")
    parser.add_argument("--dynamic", action="store_true", help="Continuously move waypoints periodically")
    parser.add_argument("--rate", type=float, default=20.0, help="Publish rate in Hz (default: 20.0)")
    args = parser.parse_args()

    rclpy.init()
    node = WaypointPublisher(topic=args.topic, dynamic=args.dynamic, rate_hz=args.rate)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

