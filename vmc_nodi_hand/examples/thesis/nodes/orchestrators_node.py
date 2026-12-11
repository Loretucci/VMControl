#!/usr/bin/env python3
"""[NEW 25/11/2026] The orchestrators process (node architecture, card 20; step 6): pgoal, pwhere and pgripper in
ONE single-threaded executor. The three nodes talk ONLY through topics (no shared variables): they can be split
into separate processes by launching nodes/pgoal_node.py, nodes/pwhere_node.py, nodes/pgripper_node.py instead.

  /perception/balls -> pgoal -> /goal_object -> pwhere -> /target -> pgripper -> /hand/finger_distance
                         /gripper/state, /vmc/home -^       /vmc/tcp -^

Options = those of the three nodes (same names; --drop is shared by pgoal and pwhere). --nodes chooses which ones
run here (e.g. --nodes pgoal pwhere, with pgripper_node.py in another terminal).

Simulation (the vmc publishes /clock = data.time):
    python3 nodes/orchestrators_node.py --ros-args -p use_sim_time:=true
Lab (system clock, as the camera):
    python3 nodes/orchestrators_node.py
"""

from pathlib import Path
import argparse
import sys

THESIS_DIR = Path(__file__).resolve().parents[1]
if str(THESIS_DIR) not in sys.path:
    sys.path.insert(0, str(THESIS_DIR))

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.utilities import remove_ros_args

from nodes import pgoal_node, pgripper_node, pwhere_node

NODES = {"pgoal": (pgoal_node, pgoal_node.PgoalNode), "pwhere": (pwhere_node, pwhere_node.PwhereNode),
         "pgripper": (pgripper_node, pgripper_node.PgripperNode)}


def parse_args(argv):
    p = argparse.ArgumentParser(description="pgoal + pwhere + pgripper in one process", conflict_handler="resolve")
    p.add_argument("--nodes", nargs="+", choices=list(NODES), default=list(NODES))
    for module, _ in NODES.values():
        module.add_args(p)
    return p.parse_args(argv)


def main():
    args = parse_args(remove_ros_args(sys.argv)[1:])
    rclpy.init(args=sys.argv)
    nodes = [NODES[name][1](args) for name in args.nodes]
    executor = SingleThreadedExecutor()
    for n in nodes:
        executor.add_node(n)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        for n in nodes:
            n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
