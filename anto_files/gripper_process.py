#!/usr/bin/env python3
"""G: one executor thread owns Modbus and publishes one coherent feedback snapshot.

Default mode emulates the aperture/contact. --hardware explicitly selects the
physical serial gripper and performs the same reset, activation and opening as
Antonio's original gripper_node.py.
"""

import argparse

from architecture.config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--hardware", action="store_true")
    parser.add_argument("--port", default="/dev/ttyUSB0")
    parser.add_argument("--object-width", type=float, default=.066, help="Emulated object width, metres")
    args, ros_args = parser.parse_known_args()
    config = load_config(args.config)
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import Bool, Float64, UInt8MultiArray
    from architecture import ros_io
    from architecture.hand_backend import ModbusHand, SimulatedHand
    from architecture.contracts import HandCommand

    ros_io.types()
    rclpy.init(args=ros_args)

    class HandNode(Node):
        def __init__(self):
            super().__init__("robotiq_gripper")
            self.backend = (ModbusHand(args.port, config.frame_id, config.force_setting) if args.hardware
                            else SimulatedHand(config.frame_id, args.object_width))
            self.feedback_pub = self.create_publisher(ros_io.types().GripperFeedback, config.hand_feedback_topic, 1)
            self.width_pub = self.create_publisher(Float64, "/gripper/current_distance", 1)
            self.object_pub = self.create_publisher(Bool, "/gripper/object_detected", 1)
            self.status_pub = self.create_publisher(UInt8MultiArray, "/gripper/status", 1)
            self.command_sub = self.create_subscription(ros_io.types().GripperCommand, config.hand_command_topic,
                                            ros_io.guarded(self, self.command), 1)
            self.stop_sub = self.create_subscription(Bool, "/gripper/stop", self.software_stop, 1)
            self.timer = self.create_timer(1/config.hand_hz, self.tick)
            self.get_logger().info("Physical Modbus hand" if args.hardware else "EMULATED hand: no physical gripper access")

        def command(self, msg):
            if msg.header.frame_id != config.frame_id:
                raise ValueError("Unexpected gripper command frame")
            if not self.backend.request(ros_io.read_command(msg), self.get_clock().now().nanoseconds):
                self.get_logger().warning("Gripper command rejected: stale, stopped, or unavailable", throttle_duration_sec=1.)

        def tick(self):
            hand = self.backend.poll(self.get_clock().now().nanoseconds)
            self.feedback_pub.publish(ros_io.write_hand(hand))
            self.width_pub.publish(Float64(data=hand.width_m))
            self.object_pub.publish(Bool(data=hand.available and hand.holding))
            self.status_pub.publish(UInt8MultiArray(data=[hand.activation, hand.object_status, hand.fault, hand.current_raw]))

        def software_stop(self, msg):
            if msg.data:
                now = self.get_clock().now().nanoseconds
                command = HandCommand(now, now, 0, self.backend.command.width_m, config.force_setting,
                                      True, "Software stop", not args.hardware)
                self.backend.request(command, now)
            elif not getattr(self.backend, "latched", False):
                self.backend.stopped = False

    node = None
    try:
        node = HandNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.backend.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
