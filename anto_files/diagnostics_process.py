#!/usr/bin/env python3
"""Independent diagnostics. Local driver/VMC freshness gates remain active."""

import argparse

from architecture.config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    args, ros_args = parser.parse_known_args()
    config = load_config(args.config)
    import rclpy
    from rclpy.node import Node
    from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
    from architecture import ros_io
    from architecture.contracts import fresh

    ros_io.types()
    rclpy.init(args=ros_args)

    class Diagnostics(Node):
        def __init__(self):
            super().__init__("vmc_diagnostics")
            self.latest = {}
            self.source_subscriptions = []
            self.pub = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
            self.sources = {
                "camera": (ros_io.types().DetectionArray, config.detections_topic, config.camera_timeout),
                "pmc": (ros_io.types().SelectedTarget, config.selected_topic, config.camera_timeout),
                "pgoal": (ros_io.types().Reference, config.reference_topic, config.reference_timeout),
                "vmc": (ros_io.types().VmcKinematics, config.kinematics_topic, config.state_timeout),
                "gripper": (ros_io.types().GripperFeedback, config.hand_feedback_topic, config.gripper_timeout),
            }
            for name, (message_type, topic, _) in self.sources.items():
                self.source_subscriptions.append(self.create_subscription(message_type, topic,
                                lambda msg, name=name: self.latest.__setitem__(name, msg), 1))
            self.timer = self.create_timer(1., self.tick)

        def tick(self):
            now = self.get_clock().now()
            out = DiagnosticArray()
            out.header.stamp = now.to_msg()
            for name, (_, topic, timeout) in self.sources.items():
                message = self.latest.get(name)
                status = DiagnosticStatus(name=f"vmc/{name}", hardware_id="FR3-VMC")
                status.level, status.message = DiagnosticStatus.OK, "Receiving recent data"
                if message is None or not fresh(ros_io.stamp(message), now.nanoseconds, timeout):
                    status.level, status.message = DiagnosticStatus.ERROR, "No recent source data"
                elif hasattr(message, "available") and not message.available:
                    status.level, status.message = DiagnosticStatus.ERROR, message.reason or "Gripper unavailable"
                elif hasattr(message, "valid") and not message.valid:
                    status.level, status.message = DiagnosticStatus.WARN, message.reason or "No valid target"
                elif hasattr(message, "robot_valid") and not message.robot_valid:
                    status.level, status.message = DiagnosticStatus.ERROR, message.reason or "Robot telemetry stale"
                elif hasattr(message, "reference_valid") and not message.reference_valid:
                    status.level, status.message = DiagnosticStatus.WARN, message.reason or "Holding"
                status.values = [KeyValue(key="topic", value=topic),
                    KeyValue(key="age_s", value="unknown" if message is None else
                             f"{(now.nanoseconds-ros_io.stamp(message))/1e9:.3f}")]
                out.status.append(status)
            self.pub.publish(out)

    node = Diagnostics()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
