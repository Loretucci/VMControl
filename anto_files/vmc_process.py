#!/usr/bin/env python3
"""VMC process: ROS executor thread + one numerical/control thread.

Default: integrate a local robot, never publish hardware torques. Real telemetry
requires --real. Publishing physical arm commands additionally requires
--publish-torques. The FR3 driver on PC1 remains unchanged.
"""

import argparse
from dataclasses import replace
import threading
import time

import numpy as np

from architecture.config import load_config


class Inputs:
    def __init__(self):
        self.lock = threading.Lock()
        self.robot = self.reference = None
        self.robot_version = 0

    def put(self, name, value):
        with self.lock:
            setattr(self, name, value)
            if name == "robot":
                self.robot_version += 1

    def snapshot(self):
        with self.lock:
            return self.robot, self.robot_version, self.reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--scene", help="FR3 + Robotiq scene; overrides the JSON scene")
    parser.add_argument("--real", action="store_true", help="Use measured arm joints, no arm integration")
    parser.add_argument("--publish-torques", action="store_true", help="Publish additional VMC torques to the configured controller")
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--reliable", action="store_true", help="RELIABLE robot-state/torque QoS if required by PC1")
    parser.add_argument("--duration", type=float, default=0.)
    args, ros_args = parser.parse_known_args()
    if args.publish_torques and not args.real:
        parser.error("--publish-torques requires --real")
    config = load_config(args.config)
    if args.scene:
        config = replace(config, scene=args.scene)
    from architecture.vmc_engine import VmcEngine
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64MultiArray
    from architecture import ros_io

    ros_io.types()
    engine = VmcEngine(config, simulation=not args.real)
    inputs = Inputs()
    rclpy.init(args=ros_args)
    qos = QoSProfile(depth=1, reliability=(ReliabilityPolicy.RELIABLE if args.reliable
                                          else ReliabilityPolicy.BEST_EFFORT))

    class VmcNode(Node):
        def __init__(self):
            super().__init__("vmc")
            self.state_pub = self.create_publisher(ros_io.types().VmcKinematics, config.kinematics_topic, 1)
            self.torque_pub = (self.create_publisher(Float64MultiArray, config.torque_topic, qos)
                               if args.publish_torques else None)
            self.ref_sub = self.create_subscription(ros_io.types().Reference, config.reference_topic,
                        ros_io.guarded(self, lambda msg: inputs.put("reference", ros_io.read_reference(msg))), 1)
            if args.real:
                self.robot_sub = self.create_subscription(JointState, config.robot_topic,
                                                           ros_io.guarded(self, self.robot_state), qos)

        def robot_state(self, msg):
            names = {name.rsplit("/", 1)[-1]: i for i, name in enumerate(msg.name)}
            if any(name not in names for name in engine.arm_names):
                raise ValueError("JointState lacks the seven named FR3 joints")
            ids = [names[name] for name in engine.arm_names]
            if not msg.position or len(msg.position) <= max(ids) or len(msg.velocity) <= max(ids):
                raise ValueError("JointState needs measured positions and velocities for all arm joints")
            q, dq = tuple(msg.position[i] for i in ids), tuple(msg.velocity[i] for i in ids)
            if not np.isfinite(q).all() or not np.isfinite(dq).all():
                raise ValueError("Non-finite measured robot state")
            # PC1 and PC2 clocks need not be synchronised for this receive-age gate.
            inputs.put("robot", (q, dq, self.get_clock().now().nanoseconds))

    node = VmcNode()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    ros_thread = threading.Thread(target=executor.spin, name="VMC-ROS", daemon=True)
    viewer = None
    last_robot_version = -1
    start, next_tick, next_telemetry, next_render = time.monotonic(), time.monotonic(), 0., 0.
    try:
        if args.viewer:
            from mujoco.viewer import launch_passive
            viewer = launch_passive(engine.model, engine.data)
        ros_thread.start()
        node.get_logger().info(f"{'Measured robot' if args.real else 'LOCAL SIMULATION'}; scene={engine.scene}; "
                                f"hardware torque publishing={args.publish_torques}")
        while rclpy.ok() and (viewer is None or viewer.is_running()) and (args.duration <= 0 or time.monotonic()-start < args.duration):
            robot, version, reference = inputs.snapshot()
            if robot is not None and version != last_robot_version:
                engine.set_robot_state(*robot)
                last_robot_version = version
            tau, kinematics = engine.step(node.get_clock().now().nanoseconds, reference)
            if node.torque_pub is not None:
                # No qfrc_bias term: these are ADDITIONAL VMC torques, as in H5's vmc mode.
                node.torque_pub.publish(Float64MultiArray(data=[float(x) for x in tau]))
            now = time.monotonic()
            if now >= next_telemetry:
                node.state_pub.publish(ros_io.write_kinematics(kinematics))
                next_telemetry = now + 1/config.telemetry_hz
            if viewer is not None and now >= next_render:
                with viewer.lock():
                    viewer.user_scn.ngeom = 0
                    engine.draw(viewer.user_scn)
                viewer.sync()
                next_render = now + 1/30.
            next_tick += config.timestep
            remaining = next_tick-time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
            else:
                next_tick = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        if node.torque_pub is not None and rclpy.ok():
            node.torque_pub.publish(Float64MultiArray(data=[0.]*7))
        if viewer is not None:
            viewer.close()
        executor.shutdown(timeout_sec=1.)
        if ros_thread.ident is not None:
            ros_thread.join(timeout=1.)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
