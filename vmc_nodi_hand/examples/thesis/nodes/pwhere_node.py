#!/usr/bin/env python3
"""[NEW 25/11/2026] ROS 2 node pwhere (node architecture, card 20; step 6 of the migration).

Decides where the TCP must go and why (Target = kind + pose). Logic: class Pwhere of nodes/pwhere.py (its only copy).

  sub /goal_object    vmc_msgs/Ball                     pgoal             QoS STATE (R, TL, 1)
  sub /gripper/state  std_msgs/Float32MultiArray (prov.) gripper driver    QoS SLOW  (R, V, 1)
  sub /vmc/home       geometry_msgs/PoseStamped          vmc (start pose)  QoS STATE (R, TL, 1)
  pub /target         vmc_msgs/Target                    -> pgripper, vmc  QoS STATE, only when it changes

Clock (decision 17 compares the capture stamp of the ball with the instants of the last closing and of the last
HOLDING): the gripper state has no header, so its instant = ARRIVAL time on this node's ROS clock (ros_now):
system time in lab (camera on the same PC), SIMULATED time with use_sim_time:=true (the vmc publishes /clock).
Nothing is published before the first /vmc/home (home pose and orientation) and the first /gripper/state.

Run alone:  python3 nodes/pwhere_node.py [--ros-args -p use_sim_time:=true]
Usually inside nodes/orchestrators_node.py.
"""

from pathlib import Path
import argparse
import sys

THESIS_DIR = Path(__file__).resolve().parents[1]
if str(THESIS_DIR) not in sys.path:
    sys.path.insert(0, str(THESIS_DIR))

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Float32MultiArray
from vmc_msgs.msg import Ball as BallMsg
from vmc_msgs.msg import Target as TargetMsg

from nodes.interfaces import (DEFAULTS, KIND_NAMES, SLOW, STATE, STATE_NAMES, Ball, ball_from_msg, gripper_state_from_array,
                              pose_stamped_from_msg, qos, ros_now, target_to_msg)
from nodes.pwhere import Pwhere


def add_args(p):
    p.add_argument("--goal-topic", default="/goal_object")
    p.add_argument("--gripper-state-topic", default="/gripper/state")
    p.add_argument("--home-topic", default="/vmc/home")
    p.add_argument("--target-topic", default="/target")
    # [NEW 26/11/2026] shared with the vmc (and pgoal): defaults from interfaces.DEFAULTS
    p.add_argument("--drop", type=float, nargs=2, default=list(DEFAULTS["drop"]), metavar=("X", "Y"),
                   help="Drop point on the table (m) (shared: interfaces.DEFAULTS)")
    p.add_argument("--table-z", type=float, default=DEFAULTS["table_z"],
                   help="Table plane in fr3_link0 (m) (shared: interfaces.DEFAULTS)")
    p.add_argument("--tip-clearance", type=float, default=DEFAULTS["tip_clearance"],
                   help="TCP height above the table at grasp and release (m) (shared: interfaces.DEFAULTS)")
    p.add_argument("--grasp-below-centre", type=float, default=0.013,
                   help="TCP this far below the ball centre at the grasp (m)")
    p.add_argument("--ball-timeout", type=float, default=np.inf,
                   help="A ball older than this (s) is no longer valid. Default inf = as H5")
    return p


class PwhereNode(Node):
    def __init__(self, args):
        super().__init__("pwhere")
        self.args = args
        self.pwhere = None            # created at the first /vmc/home
        self.goal = Ball.none()
        self.hand = None              # last GripperState
        self.last_pub = None
        self.pub = self.create_publisher(TargetMsg, args.target_topic, qos(STATE))
        self.create_subscription(BallMsg, args.goal_topic, self._goal_cb, qos(STATE))
        self.create_subscription(Float32MultiArray, args.gripper_state_topic, self._hand_cb, qos(SLOW))
        self.create_subscription(PoseStamped, args.home_topic, self._home_cb, qos(STATE))
        self.get_logger().info(f"pwhere: {args.goal_topic} + {args.gripper_state_topic} + {args.home_topic} -> "
                               f"{args.target_topic} | drop {args.drop}, table z {args.table_z}, clearance "
                               f"{args.tip_clearance}, below centre {args.grasp_below_centre}, timeout {args.ball_timeout}")

    def _home_cb(self, msg):
        try:
            _, home = pose_stamped_from_msg(msg)
            # a new /vmc/home (vmc restarted) recreates Pwhere: it starts again from HOME and the instants of decision 17
            # are reset (kept on purpose, 26/11: simpler; the next stable gripper state decides the kind again)
            tcp_z_min = self.args.table_z + self.args.tip_clearance
            self.pwhere = Pwhere([self.args.drop[0], self.args.drop[1], tcp_z_min], home.position, tcp_z_min,
                                 self.args.grasp_below_centre, self.args.ball_timeout, home.rotation)
            self.last_pub = None
            self.get_logger().info(f"home {np.round(home.position, 3)} (orientation from the vmc)")
            self._decide()
        except Exception as e:
            self.get_logger().error(f"/vmc/home: {e}")

    def _goal_cb(self, msg):
        try:
            self.goal = ball_from_msg(msg)
            self._decide()
        except Exception as e:
            self.get_logger().error(f"/goal_object: {e}")

    def _hand_cb(self, msg):
        try:
            self.hand = gripper_state_from_array(msg.data, ros_now(self))   # arrival time, this node's clock
        except ValueError as e:
            self.get_logger().warn(f"/gripper/state ignored: {e}")
            return
        try:
            self._decide()
        except Exception as e:
            self.get_logger().error(f"/gripper/state: {e}")

    def _decide(self):
        if self.pwhere is None or self.hand is None:       # nothing before /vmc/home and the first /gripper/state
            return
        old_kind = self.pwhere.kind
        target = self.pwhere.step(self.goal, self.hand, ros_now(self))
        if self.last_pub is None or target.changed(self.last_pub):
            self.pub.publish(target_to_msg(target))
            if self.last_pub is None:
                self.get_logger().info(f"t = {ros_now(self):6.2f} s first target: {KIND_NAMES[target.kind]} "
                                       f"(hand {STATE_NAMES[self.hand.state]})")
            elif target.kind != old_kind:
                self.get_logger().info(f"t = {ros_now(self):6.2f} s kind {KIND_NAMES[old_kind]} -> "
                                       f"{KIND_NAMES[target.kind]} (hand {STATE_NAMES[self.hand.state]})")
            self.last_pub = target


def main():
    args = add_args(argparse.ArgumentParser(description="pwhere node")).parse_args(remove_ros_args(sys.argv)[1:])
    rclpy.init(args=sys.argv)
    node = PwhereNode(args)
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
