#!/usr/bin/env python3
"""Franka FR3 Robot State Synchronization with Continuous Simulated Masses in MuJoCo.

Demonstrates:
1. Loading a scene with the Franka FR3 robot alongside independent dynamic simulated
   masses (a free-floating/interacting sphere and a continuously swinging pendulum).
2. Resetting / updating the robot joint state (qpos, qvel) from an external ROS stream
   (e.g. real robot joint states) using selective state injection.
3. Ensuring that simulated masses in the MuJoCo world continue their physical motion
   (momentum, trajectories, and collisions) completely uninterrupted across robot state resets.
4. Using the VMC VirtualMechanism and VirtualConnection abstractions to create compliant virtual
   spring-damper coupling between the synchronized robot end-effector and simulated masses.
5. Using the general mujoco_vmc.RobotROSBridge for state receiving, state publishing,
   and torque publishing.
"""

import argparse
from pathlib import Path
import sys
import time

# Ensure project root is in sys.path
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import mujoco
from mujoco import viewer
import numpy as np

from mujoco_vmc import (
    LinearDamper,
    MuJoCoBody,
    MuJoCoSite,
    RobotROSBridge,
    RobotStateSynchronizer,
    TanhSpring,
    VirtualConnection,
    VirtualMechanism,
    draw_spring_damper,
    load_env,
)


def main():
    parser = argparse.ArgumentParser(description="Franka FR3 Robot State Reset with Continuous Masses")
    parser.add_argument(
        "--update-state",
        action="store_true",
        help="Update robot state from external ROS 2 topic (locks simulation step to incoming packets)",
    )
    parser.add_argument(
        "--sub-topic",
        "--topic",
        dest="topic",
        type=str,
        default="/robot/joint_states",
        help="ROS 2 topic to receive JointState (default: /robot/joint_states)",
    )
    parser.add_argument(
        "--reliable",
        action="store_true",
        help="Use reliable QoS instead of best-effort (default: False, best-effort)",
    )
    parser.add_argument(
        "--disable-spring",
        action="store_true",
        help="Disable the virtual spring between robot EE and dynamic sphere",
    )
    # Publishing arguments powered by general RobotROSBridge
    parser.add_argument(
        "--publish-state",
        action="store_true",
        help="Enable publishing MuJoCo robot state to ROS 2 (sensor_msgs/msg/JointState)",
    )
    parser.add_argument(
        "--publish-torques",
        action="store_true",
        help="Enable publishing total computed robot torques to ROS 2 (std_msgs/msg/Float64MultiArray)",
    )
    parser.add_argument(
        "--state-pub-topic",
        type=str,
        default="/mujoco/robot/joint_states",
        help="Topic name for publishing robot state (default: /mujoco/robot/joint_states)",
    )
    parser.add_argument(
        "--torque-pub-topic",
        type=str,
        default="/mujoco/robot/torques",
        help="Topic name for publishing robot torques (default: /mujoco/robot/torques)",
    )
    parser.add_argument(
        "--torque-mode",
        type=str,
        choices=["total", "vmc"],
        default="total",
        help="Torque publishing mode: 'total' (VMC forces + gravity/bias) or 'vmc' (pure VMC interaction torques)",
    )
    parser.add_argument(
        "--pub-rate",
        type=float,
        default=50.0,
        help="Publishing rate in Hz for outgoing ROS topics (default: 50.0)",
    )
    parser.add_argument(
        "--timestep",
        type=float,
        default=0.001,
        help="Simulation physics timestep in seconds (default: 0.001 s, i.e. 1000 Hz matching Franka FCI)",
    )
    parser.add_argument("--headless", action="store_true", help="Run in headless mode without passive viewer")
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Simulation duration in seconds if running headless (<= 0 runs indefinitely)",
    )
    args = parser.parse_args()

    # 1. Load scene containing robot and dynamic simulated masses
    model = load_env("scene_robot_and_masses.xml")
    model.opt.timestep = args.timestep
    data = mujoco.MjData(model)

    # Disable built-in position servos on the robot so it acts kinematically / torque-free
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION

    # 2. Initialize Selective State Synchronizer
    synchronizer = RobotStateSynchronizer(model)

    # 3. Resolve Attachment Site and Object Body IDs
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    if site_id == -1:
        raise ValueError("Site 'attachment_site' not found in model.")
    sphere_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "dynamic_sphere")
    pendulum_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pendulum_bob")

    # 4. Optional VMC Coupling: Connect Robot End-Effector to Dynamic Sphere
    robot_ee_handle = MuJoCoSite(site_id, name="attachment_site")
    sphere_handle = MuJoCoBody(sphere_body_id, name="dynamic_sphere")

    connection = VirtualConnection(
        source=robot_ee_handle,
        target=sphere_handle,
        components=[
            TanhSpring(stiffness=200.0, max_force=35.0),
            LinearDamper(damping=15.0),
        ],
        enabled=not args.disable_spring,
        name="ee_to_sphere",
    )
    mechanism = VirtualMechanism([connection])

    # 5. Initialize General Package ROS 2 Bridge
    sub_topic = args.topic if args.update_state else None
    pub_state_topic = args.state_pub_topic if args.publish_state else None
    pub_torque_topic = args.torque_pub_topic if args.publish_torques else None

    bridge = RobotROSBridge(
        synchronizer=synchronizer,
        sub_topic=sub_topic,
        pub_state_topic=pub_state_topic,
        pub_torque_topic=pub_torque_topic,
        pub_rate_hz=args.pub_rate,
        reliable=args.reliable,
    )
    bridge.start()

    # Give the pendulum an initial angular offset so it swings noticeably
    pendulum_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "pendulum_joint")
    if pendulum_joint_id != -1:
        data.qpos[model.jnt_qposadr[pendulum_joint_id]] = 0.8  # ~45 degrees

    print(f"\n==================================================================")
    print(f" Franka FR3 State Reset with Continuous Masses (MuJoCo)")
    print(f" - Robot Joints: {synchronizer.joint_names}")
    print(f" - Dynamic Masses: 'dynamic_sphere' (freejoint) & 'pendulum_bob' (hinge)")
    print(f" - Virtual Spring Connection: {'Enabled' if not args.disable_spring else 'Disabled'}")
    print(f" - State Publishing: {'ON (' + str(pub_state_topic) + ')' if args.publish_state else 'OFF'}")
    print(f" - Torque Publishing: {'ON (' + str(pub_torque_topic) + ' [' + args.torque_mode + '])' if args.publish_torques else 'OFF'}")
    print(f"==================================================================\n")

    dt = model.opt.timestep

    if model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    if pendulum_joint_id != -1:
        data.qpos[model.jnt_qposadr[pendulum_joint_id]] = 0.8

    update_count = 0
    last_log_time = time.time()

    def step_iteration(current_sim_time: float):
        nonlocal update_count, last_log_time

        # A. SELECTIVE STATE INJECTION (Lockstep if update_state enabled):
        if args.update_state:
            bridge.wait_for_new_state(timeout=0.01)
            state_updated = bridge.apply_incoming_state(data, forward=True)
            if state_updated:
                update_count += 1
                if time.time() - last_log_time > 1.0:
                    print(
                        f"[STATE SYNC] Injected robot state #{update_count} at t={current_sim_time:.2f}s "
                        f"(pendulum angle={data.qpos[model.jnt_qposadr[pendulum_joint_id]]:.2f} rad, "
                        f"sphere z={data.xpos[sphere_body_id][2]:.3f}m)"
                    )
                    last_log_time = time.time()

        # C. Evaluate Virtual Mechanism
        data.qfrc_applied[:] = 0.0
        mechanism.apply(model, data)

        # D. Publish current state and computed torques to ROS 2 via general bridge
        vmc_torques = np.array([data.qfrc_applied[adr] for adr in synchronizer.qvel_indices], dtype=float)
        if args.torque_mode == "total":
            bias_torques = np.array([data.qfrc_bias[adr] for adr in synchronizer.qvel_indices], dtype=float)
            computed_torques = vmc_torques + bias_torques
        else:
            computed_torques = vmc_torques

        if args.update_state:
            bridge.publish_now(data, torques=computed_torques)
        else:
            bridge.publish(data, torques=computed_torques)

        # Apply gravity compensation to all DOFs in MuJoCo (robot and dynamic masses)
        data.qfrc_applied[:] += data.qfrc_bias[:]

        # E. Forward Physics Integration
        mujoco.mj_step(model, data)

    if args.headless:
        t_start = time.perf_counter()
        sim_time = 0.0
        try:
            while args.duration <= 0 or sim_time < args.duration:
                wall_time = time.perf_counter() - t_start
                if wall_time - sim_time > 0.1:
                    sim_time = wall_time

                while sim_time < wall_time and (args.duration <= 0 or sim_time < args.duration):
                    step_iteration(sim_time)
                    sim_time += dt

                time.sleep(0.0002)
        except KeyboardInterrupt:
            print("\n[INFO] Headless simulation interrupted by user.")
        print("[INFO] Headless run completed.")
    else:
        t_start = time.perf_counter()
        sim_time = 0.0
        render_interval = 1.0 / 60.0
        last_render = 0.0

        with viewer.launch_passive(model, data) as v:
            while v.is_running():
                wall_time = time.perf_counter() - t_start

                if wall_time - sim_time > 0.1:
                    sim_time = wall_time

                while sim_time < wall_time:
                    step_iteration(sim_time)
                    sim_time += dt

                # F. Sync viewer at 60 Hz with dynamic spring-damper rendering
                if wall_time - last_render >= render_interval:
                    if v.user_scn is not None and connection.enabled:
                        with v.lock():
                            v.user_scn.ngeom = 0
                            p_ee = data.site_xpos[site_id]
                            p_sp = data.xpos[sphere_body_id]
                            draw_spring_damper(
                                scene=v.user_scn,
                                p_source=p_ee,
                                p_target=p_sp,
                                radius=0.004,
                                max_extension=0.15,
                                draw_anchor=False,
                            )

                    v.sync()
                    last_render = wall_time
                else:
                    time.sleep(0.0002)


if __name__ == "__main__":
    main()
