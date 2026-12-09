#!/usr/bin/env python3
"""[NEW 24/11/2026] ROS 2 node pgripper (node architecture, card 20; step 5 of the migration).

Decides only "open / close the hand", from the target and the TCP. It does NOT read the hand (decision 3).
The logic is the class Pgripper of nodes/pgripper.py (its only copy); this file is only the ROS wrapper.

  sub /target                vmc_msgs/Target      pwhere (orchestrators)            QoS STATE (R, TL, 1)
  sub /vmc/tcp               nav_msgs/Odometry    vmc (vmc_node.py), 100 Hz           QoS FAST  (BE, V, 1)
  pub /hand/finger_distance  std_msgs/Float64     -> gripper driver (and the simulated gripper of vmc_node.py)
                                                  QoS STATE (R, TL, 1), ONLY when the opening changes

Rules of the wrapper:
  - nothing is published before the first /target AND the first /vmc/tcp;
  - a decision on every /vmc/tcp (arrivals, 100 Hz) and on every /target (new kind or pose);
  - restarted (Ctrl+C + relaunch): /target is latched (TL), so it starts again from the last target; the TCP stream
    resumes by itself; "arrived" is recomputed from the current error;
  - try/except in every callback: a bad message is logged, the node keeps running.

Since step 6 usually inside nodes/orchestrators_node.py (with pgoal and pwhere); still runnable alone.
Run (from examples/thesis, after `source /opt/ros/humble/setup.bash` and `source <repo>/install/setup.bash`):
    python3 nodes/pgripper_node.py
    python3 nodes/pgripper_node.py --cmd-topic /prova/gripper          # dry run: the real hand does not move
Parameters (same names and defaults as H5 at step 1b-ii): --close-tol --drop-tol --close-speed --reopen-tol
--grasp-width --release-width --close-width.
"""

from pathlib import Path
import argparse
import sys

THESIS_DIR = Path(__file__).resolve().parents[1]          # examples/thesis (for "nodes.*")
if str(THESIS_DIR) not in sys.path:
    sys.path.insert(0, str(THESIS_DIR))

import rclpy
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64
from vmc_msgs.msg import Target as TargetMsg

from nodes.interfaces import DEFAULTS, FAST, KIND_NAMES, STATE, qos, target_from_msg, tcp_state_from_odometry
from nodes.pgripper import Pgripper


def add_args(p):
    p.add_argument("--target-topic", default="/target")
    p.add_argument("--tcp-topic", default="/vmc/tcp")
    p.add_argument("--cmd-topic", default="/hand/finger_distance",
                   help="Opening command (Float64, m); e.g. /prova/gripper for a dry run")
    p.add_argument("--close-tol", type=float, default=0.015,
                   help="Close when the TCP is closer than this to the grasp point, in xy and in z (m)")
    p.add_argument("--drop-tol", type=float, default=0.015,
                   help="Open when the TCP is closer than this to the drop point (m)")
    p.add_argument("--close-speed", type=float, default=0.02, help="... and the TCP is slower than this (m/s)")
    p.add_argument("--reopen-tol", type=float, default=0.03,
                   help="Hysteresis: 'arrived' ends when the TCP is farther than this from the target (m)")
    p.add_argument("--grasp-width", type=float, default=DEFAULTS["grasp_width"],   # [NEW 26/11/2026]
                   help="Opening with the hand empty (m) (shared with the vmc: interfaces.DEFAULTS)")
    p.add_argument("--release-width", type=float, default=0.11, help="Opening to release the object (m)")
    p.add_argument("--close-width", type=float, default=0.001, help="Command used to close (m)")
    return p


def parse_args(argv):
    return add_args(argparse.ArgumentParser(description="pgripper node: open / close the hand")).parse_args(argv)


class PgripperNode(Node):
    def __init__(self, args):
        super().__init__("pgripper")
        self.pgripper = Pgripper(args.close_tol, args.drop_tol, args.close_speed, args.reopen_tol,
                                 args.grasp_width, args.release_width, args.close_width)
        self.target = None          # last Target received
        self.tcp = None             # last TcpState received
        self.last_cmd = None        # last opening published
        self.cmd_pub = self.create_publisher(Float64, args.cmd_topic, qos(STATE))
        self.create_subscription(TargetMsg, args.target_topic, self._target_cb, qos(STATE))
        self.create_subscription(Odometry, args.tcp_topic, self._tcp_cb, qos(FAST))
        self.get_logger().info(
            f"pgripper: {args.target_topic} + {args.tcp_topic} -> {args.cmd_topic} | close/drop tol "
            f"{args.close_tol}/{args.drop_tol} m, speed {args.close_speed} m/s, reopen {args.reopen_tol} m | widths "
            f"grasp {args.grasp_width} release {args.release_width} close {args.close_width} m")

    def _target_cb(self, msg):
        try:
            first = self.target is None
            self.target = target_from_msg(msg)
            if first:
                self.get_logger().info(f"first /target: {KIND_NAMES.get(self.target.kind, self.target.kind)}")
            self._decide()
        except Exception as e:                      # a callback must never kill the node
            self.get_logger().error(f"/target: {e}")

    def _tcp_cb(self, msg):
        try:
            self.tcp = tcp_state_from_odometry(msg)
            self._decide()
        except Exception as e:
            self.get_logger().error(f"/vmc/tcp: {e}")

    def _decide(self):
        if self.target is None or self.tcp is None:  # nothing before the first /target AND the first /vmc/tcp
            return
        cmd = self.pgripper.step(self.target, self.tcp)
        if cmd != self.last_cmd:                    # command = state (TL): publish only when it changes
            self.cmd_pub.publish(Float64(data=float(cmd)))
            self.last_cmd = cmd
            self.get_logger().info(
                f"t = {self.tcp.header.stamp:6.2f} s command {1000 * cmd:.0f} mm "
                f"({KIND_NAMES.get(self.target.kind, self.target.kind)}, arrived {self.pgripper.arrived})")


def main():
    args = parse_args(remove_ros_args(sys.argv)[1:])
    rclpy.init(args=sys.argv)                 # [NEW 25/11/2026] --ros-args (e.g. -p use_sim_time:=true) honoured
    node = PgripperNode(args)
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
