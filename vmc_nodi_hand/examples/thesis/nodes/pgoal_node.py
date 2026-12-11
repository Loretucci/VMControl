#!/usr/bin/env python3
"""[NEW 25/11/2026] ROS 2 node pgoal (node architecture, card 20; step 6 of the migration).

Chooses the ball to grasp from what the camera sees. Logic: class Pgoal of nodes/pgoal.py (its only copy).

  sub /perception/balls  geometry_msgs/PoseArray (provisional BallArray)   camera    QoS SLOW  (R, V, 1)
  pub /goal_object       vmc_msgs/Ball                                     -> pwhere QoS STATE (R, TL, 1)

/goal_object is published at EVERY accepted capture (new stamp), not only when the ball moves: pwhere's validity
rule (decision 17: captured after the last closing and after the last HOLDING) needs the stamp of the LAST capture.
Stamps: header.stamp of the capture, kept as they are (camera and pwhere on the same clock: system time in lab,
/clock of the vmc in simulation).

Run alone:  python3 nodes/pgoal_node.py [--ros-args -p use_sim_time:=true]
Usually inside nodes/orchestrators_node.py.
"""

from pathlib import Path
import argparse
import sys

THESIS_DIR = Path(__file__).resolve().parents[1]
if str(THESIS_DIR) not in sys.path:
    sys.path.insert(0, str(THESIS_DIR))

import rclpy
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from geometry_msgs.msg import PoseArray
from vmc_msgs.msg import Ball as BallMsg

from nodes.interfaces import DEFAULTS, SLOW, STATE, ball_array_from_pose_array, ball_to_msg, qos
from nodes.pgoal import Pgoal


def add_args(p):
    p.add_argument("--balls-topic", default="/perception/balls")
    p.add_argument("--goal-topic", default="/goal_object")
    p.add_argument("--confirm-tol", type=float, default=0.01,
                   help="Two consecutive captures must agree within this distance (m); <= 0: single shot")
    p.add_argument("--workspace", type=float, nargs=6, default=[0.25, 0.85, -0.45, 0.45, 0.02, 0.40],
                   metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"),
                   help="Box (base frame, m) the ball centre must be inside")
    p.add_argument("--drop", type=float, nargs=2, default=list(DEFAULTS["drop"]), metavar=("X", "Y"),   # [NEW 26/11/2026]
                   help="Drop point on the table (m) (shared with the vmc and pwhere: interfaces.DEFAULTS)")
    p.add_argument("--drop-radius", type=float, default=0.06,
                   help="A ball closer than this to the drop point is delivered: not picked again (m)")
    return p


class PgoalNode(Node):
    def __init__(self, args):
        super().__init__("pgoal")
        self.pgoal = Pgoal(args.confirm_tol, args.workspace, args.drop, args.drop_radius)
        self.last_pub = None
        self.pub = self.create_publisher(BallMsg, args.goal_topic, qos(STATE))
        self.create_subscription(PoseArray, args.balls_topic, self._balls_cb, qos(SLOW))
        self.get_logger().info(f"pgoal: {args.balls_topic} -> {args.goal_topic} | confirm {args.confirm_tol} m, "
                               f"drop {args.drop} radius {args.drop_radius} m, workspace {args.workspace}")

    def _balls_cb(self, msg):
        try:
            self.pgoal.on_balls(ball_array_from_pose_array(msg))
            goal = self.pgoal.goal_object()
            if goal.valid and goal is not self.last_pub:      # a new accepted capture (new stamp)
                self.pub.publish(ball_to_msg(goal))
                if self.last_pub is None or goal.moved(self.last_pub, 0.01):
                    self.get_logger().info(f"goal object {goal.center.round(3)} (stamp {goal.header.stamp:.2f} s)")
                self.last_pub = goal
        except Exception as e:                                # a callback must never kill the node
            self.get_logger().error(f"/perception/balls: {e}")


def main():
    args = add_args(argparse.ArgumentParser(description="pgoal node")).parse_args(remove_ros_args(sys.argv)[1:])
    rclpy.init(args=sys.argv)
    node = PgoalNode(args)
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
