#!/usr/bin/env python3
"""One process, three nodes, one non-blocking SingleThreadedExecutor."""

import argparse

from architecture.config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Shared JSON configuration")
    args, ros_args = parser.parse_known_args()
    config = load_config(args.config)
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from architecture import pmc, pgoal, pmg, ros_io

    ros_io.types()
    rclpy.init(args=ros_args)
    executor = SingleThreadedExecutor()
    nodes = []
    try:
        for module in (pmc, pgoal, pmg):
            node = module.make_node(config)
            nodes.append(node)
            executor.add_node(node)
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        for node in nodes:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
