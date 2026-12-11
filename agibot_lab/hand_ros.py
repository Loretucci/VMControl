"""Replay a simulated right-hand O12 trajectory through the official ROS 2 node."""

import argparse
import math
from pathlib import Path
import time

from o12_trajectory import JOINT_NAMES, read_trajectory


COMMAND_TOPIC = "/o12/right/joint_cmd"
STATE_TOPIC = "/o12/right/joint_states"


# The offline path has no ROS 2 import and works on the simulation computer.
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path, help="CSV produced by hand_lab.py")
    parser.add_argument("--speed", type=float, default=0.25,
                        help="Playback speed relative to simulation (default: 0.25)")
    parser.add_argument("--execute", action="store_true",
                        help="Publish position commands to the real right hand")
    parser.add_argument("--feedback-timeout", type=float, default=1.0,
                        help="Maximum wait in seconds for each position readback")
    parser.add_argument("--tracking-tolerance", type=float, default=0.15,
                        help="Stop if any measured joint is this far from its command, in rad")
    args = parser.parse_args()
    if not 0.0 < args.speed <= 1.0:
        parser.error("--speed must be in (0, 1]")
    for value, flag in ((args.feedback_timeout, "--feedback-timeout"),
                        (args.tracking_tolerance, "--tracking-tolerance")):
        if not math.isfinite(value) or value <= 0.0:
            parser.error(f"{flag} must be finite and positive")
    try:
        samples = read_trajectory(args.trajectory, args.speed)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return args, samples


def ordered_positions(message):
    """Read a valid O12 state, in SDK order, including unnamed driver messages."""
    if len(message.position) != len(JOINT_NAMES) or not all(map(math.isfinite, message.position)):
        return None
    if not message.name:
        return tuple(message.position)
    if len(message.name) != len(JOINT_NAMES) or set(message.name) != set(JOINT_NAMES):
        return None
    by_name = dict(zip(message.name, message.position))
    return tuple(by_name[name] for name in JOINT_NAMES)


def play(samples, args):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState

    # Humble's init() returns None, while newer releases also support a context manager.
    rclpy.init()
    try:
        node = rclpy.create_node("o12_right_position_replay")
        try:
            replay(node, rclpy, JointState, qos_profile_sensor_data, samples, args)
        finally:
            node.destroy_node()
    finally:
        rclpy.try_shutdown()


def replay(node, rclpy, message_type, state_qos, samples, args):
    publisher = node.create_publisher(message_type, COMMAND_TOPIC, 1)
    feedback = None

    def receive_state(message):
        nonlocal feedback
        feedback = ordered_positions(message)

    node.create_subscription(message_type, STATE_TOPIC, receive_state, state_qos)
    discovery_deadline = time.monotonic() + 5.0
    while rclpy.ok():
        if publisher.get_subscription_count() and node.count_publishers(STATE_TOPIC):
            break
        if time.monotonic() >= discovery_deadline:
            raise RuntimeError(f"AGIBOT driver endpoints unavailable on {COMMAND_TOPIC} and {STATE_TOPIC}.")
        rclpy.spin_once(node, timeout_sec=0.1)

    previous_time = 0.0
    next_command = time.monotonic()
    peak_tracking_error = 0.0
    for time_s, positions in samples:
        next_command += (time_s - previous_time) / args.speed
        while rclpy.ok() and time.monotonic() < next_command:
            rclpy.spin_once(node, timeout_sec=max(0.0, next_command - time.monotonic()))
        if not rclpy.ok():
            return

        # The official driver publishes joint_states in response to joint_cmd.
        # Pace commands from their actual send time so a slow reply cannot
        # cause a burst of queued setpoints or shorten the next interval.
        feedback = None
        command = message_type()
        command.header.stamp = node.get_clock().now().to_msg()
        command.name = list(JOINT_NAMES)
        command.position = positions
        next_command = time.monotonic()
        publisher.publish(command)
        deadline = next_command + args.feedback_timeout
        while feedback is None and rclpy.ok():
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise RuntimeError(f"No valid joint readback after the command at t={time_s:.3f} s.")
            rclpy.spin_once(node, timeout_sec=remaining)
        if not rclpy.ok():
            return
        errors = [abs(target - actual) for target, actual in zip(positions, feedback)]
        largest = max(range(len(errors)), key=errors.__getitem__)
        peak_tracking_error = max(peak_tracking_error, errors[largest])
        if errors[largest] > args.tracking_tolerance:
            raise RuntimeError(f"Tracking error at t={time_s:.3f} s on {JOINT_NAMES[largest]}: "
                               f"{errors[largest]:.3f} rad.")
        previous_time = time_s
    node.get_logger().info(f"Checked {len(samples)} position commands. "
                           f"Peak tracking error: {peak_tracking_error:.3f} rad.")


def main():
    args, samples = parse_args()
    print(f"Validated {len(samples)} samples at {args.speed:g}x "
          f"({samples[-1][0] / args.speed:.2f} s nominal playback).")
    if args.execute:
        try:
            play(samples, args)
        except (ImportError, RuntimeError) as error:
            raise SystemExit(str(error)) from error
    else:
        print("Offline validation. ROS 2 publishing is enabled only with --execute.")


if __name__ == "__main__":
    main()
