#!/usr/bin/env python3
"""Franka FR3 Compliant Rotation around Robotiq 2F-140 Gripper Finger Axis.

Demonstrates:
1. Calculating the exact fingertip pad coordinates of a Robotiq 2F-140 gripper mounted
   on the Franka FR3 tool flange (TCP / attachment_site), based on the open gripper URDF geometry:
     - Left Finger Pad in link7:  [-0.068017, 0.0, 0.300963] m
     - Right Finger Pad in link7: [ 0.068017, 0.0, 0.300963] m
     - Flange TCP offset (link8): [ 0.0,      0.0, 0.107000] m
   Sites and visual gripper geometry are synthesized programmatically in MjSpec
   WITHOUT modifying or generating any XML files on disk.
2. Two Anchor Modes:
   - Mode 1 (Current / Auto): Anchors the two target points to the initial positions of the fingers.
   - Mode 2 (Custom): Defines custom 3D points in space via --left-point and --right-point.
3. Virtual Mechanism:
   Attaches a TanhSpring and LinearDamper to each fingertip.
   Because both fingertips are compliantly pinned to the axis endpoints, the robot is free
   to rotate around the axis connecting the fingers, while all off-axis translation and rotation
   are compliantly resisted.
4. Visualization:
   Dynamically renders the springs and dampers in the 3D viewer, transitioning from green to red
   as extension increases.
5. Dual Simulation / Hardware Execution:
   - Standalone Simulation Mode: Runs immediately in MuJoCo; applies an external perturbation
     torque/force after --force-start seconds so you can see the springs and rotation in action.
   - Hardware Mode: Synchronizes via ROS 2 with safe lockstep execution.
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
    MuJoCoSite,
    ObjectState,
    RobotROSBridge,
    RobotStateSynchronizer,
    StaticObject,
    TanhSpring,
    VirtualConnection,
    VirtualMechanism,
    draw_capsule_line,
    draw_sphere,
    render_mechanism_springs,
    resolve_menagerie_path,
)

# Robotiq 2F-140 Finger Pad Offsets relative to fr3_link7 origin (Joint 7):
# Derived from fr3_with_robotiq_140.urdf:
#   link8 (attachment_site) z = +0.107 m
#   robotiq base joint z = +0.017 m, rpy = [0, 0, -pi/2]
#   Finger pad stroke (open): 140 mm span (±68.017 mm along local X axis)
#   Total z offset from link7 = 0.107 + 0.017 + 0.176963 = 0.300963 m
LEFT_PAD_LINK7 = np.array([-0.068017, 0.0, 0.300963])
RIGHT_PAD_LINK7 = np.array([0.068017, 0.0, 0.300963])


def build_robotiq_model(menagerie_path: Path) -> mujoco.MjModel:
    """Dynamically adds Robotiq 2F-140 finger sites and visual geometry in MjSpec."""
    scene_xml = menagerie_path / "franka_fr3" / "scene.xml"
    spec = mujoco.MjSpec.from_file(str(scene_xml))

    ee_candidates = ["fr3_hand", "hand", "fr3_link7", "link7"]
    ee_spec = next(b for b in spec.bodies if b.name in ee_candidates)

    # 1. Add Gripper Base visual geometry (cylinder / mount)
    ee_spec.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        fromto=[0.0, 0.0, 0.107, 0.0, 0.0, 0.180],
        size=[0.038, 0.0, 0.0],
        rgba=[0.18, 0.18, 0.20, 0.85],
        contype=0,
        conaffinity=0,
    )

    # 2. Add Left & Right Finger visual bars (open pose)
    ee_spec.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.0, 0.180, LEFT_PAD_LINK7[0], LEFT_PAD_LINK7[1], LEFT_PAD_LINK7[2]],
        size=[0.008, 0.0, 0.0],
        rgba=[0.25, 0.25, 0.28, 0.9],
        contype=0,
        conaffinity=0,
    )
    ee_spec.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.0, 0.180, RIGHT_PAD_LINK7[0], RIGHT_PAD_LINK7[1], RIGHT_PAD_LINK7[2]],
        size=[0.008, 0.0, 0.0],
        rgba=[0.25, 0.25, 0.28, 0.9],
        contype=0,
        conaffinity=0,
    )

    # 3. Add fingertip pad sites for Virtual Mechanism attachments
    ee_spec.add_site(
        name="robotiq_left_pad",
        pos=LEFT_PAD_LINK7.tolist(),
        size=[0.010, 0.0, 0.0],
        rgba=[0.1, 0.8, 1.0, 0.9],
    )
    ee_spec.add_site(
        name="robotiq_right_pad",
        pos=RIGHT_PAD_LINK7.tolist(),
        size=[0.010, 0.0, 0.0],
        rgba=[0.1, 0.8, 1.0, 0.9],
    )

    model = spec.compile()
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION
    return model


def main():
    parser = argparse.ArgumentParser(description="Franka FR3 Robotiq Finger Axis Rotation Demonstration")
    # ROS 2 Toggles
    parser.add_argument("--update-state", action="store_true", help="Synchronize robot joint state from real robot over ROS 2")
    parser.add_argument("--publish-state", action="store_true", help="Publish MuJoCo robot state to ROS 2")
    parser.add_argument("--publish-torques", action="store_true", help="Publish computed VMC torques to ROS 2")
    parser.add_argument("--reliable", action="store_true", help="Use RELIABLE QoS instead of default BEST_EFFORT")
    parser.add_argument("--sub-topic", "--topic", dest="sub_topic", type=str, default="/robot/joint_states", help="Topic to receive robot states")
    parser.add_argument("--pub-state-topic", type=str, default="/mujoco/robot/joint_states", help="Topic to publish robot states")
    parser.add_argument("--pub-torque-topic", type=str, default="/mujoco/robot/torques", help="Topic to publish torques")

    # Anchor Mode Configuration
    parser.add_argument("--left-point", nargs=3, type=float, default=None, help="Custom 3D coordinates for Left Anchor (e.g. --left-point 0.45 -0.068 0.45)")
    parser.add_argument("--right-point", nargs=3, type=float, default=None, help="Custom 3D coordinates for Right Anchor (e.g. --right-point 0.45 0.068 0.45)")

    # Spring-Damper Parameters
    parser.add_argument("--stiffness", type=float, default=1200.0, help="Tanh spring stiffness for each finger in N/m (default: 1200.0)")
    parser.add_argument("--damping", type=float, default=50.0, help="Linear damping for each finger in N*s/m (default: 50.0)")
    parser.add_argument("--max-force", type=float, default=80.0, help="Maximum saturating force per finger spring in N (default: 80.0)")

    # Simulation Perturbation (Simulation mode only)
    parser.add_argument("--pert-torque", type=float, default=6.0, help="Magnitude of external disturbance torque applied around the finger axis in N*m (default: 6.0)")
    parser.add_argument("--pert-force", type=float, default=15.0, help="Magnitude of external disturbance force applied to EE in N (default: 15.0)")
    parser.add_argument("--force-start", type=float, default=3.0, help="Time in seconds to apply external disturbance (default: 3.0 s)")
    parser.add_argument("--force-duration", type=float, default=4.0, help="Duration of disturbance in seconds (default: 4.0 s)")

    # Execution Options
    parser.add_argument("--headless", action="store_true", help="Run without passive 3D viewer")
    parser.add_argument("--duration", type=float, default=0.0, help="Simulation duration in seconds when running headless (<=0 runs indefinitely)")
    parser.add_argument("--timestep", type=float, default=0.001, help="Simulation timestep in seconds (default: 0.001 s = 1000 Hz FCI rate)")
    args = parser.parse_args()

    # Safety Validation: publishing torques requires receiving robot states
    if args.publish_torques and not args.update_state:
        raise ValueError("Configuration error: --publish-torques requires --update-state to be enabled.")

    # 1. Build model with Robotiq sites
    menagerie_path = resolve_menagerie_path()
    model = build_robotiq_model(menagerie_path)
    model.opt.timestep = args.timestep
    data = mujoco.MjData(model)

    # Reset to home keyframe
    if model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    synchronizer = RobotStateSynchronizer(model)

    # 2. Start ROS 2 Bridge if any ROS feature is active
    bridge = None
    if args.update_state or args.publish_state or args.publish_torques:
        bridge = RobotROSBridge(
            synchronizer=synchronizer,
            sub_topic=args.sub_topic if args.update_state else None,
            pub_state_topic=args.pub_state_topic if args.publish_state else None,
            pub_torque_topic=args.pub_torque_topic if args.publish_torques else None,
            pub_rate_hz=0.0,  # 0.0 indicates direct zero-delay publish_now in 1 kHz lockstep
            node_name="fr3_robotiq_finger_axis",
            reliable=args.reliable,
        )
        bridge.start()

    # 3. Resolve finger sites
    left_site_id = model.site("robotiq_left_pad").id
    right_site_id = model.site("robotiq_right_pad").id
    robot_left_pad = MuJoCoSite(left_site_id, "robotiq_left_pad")
    robot_right_pad = MuJoCoSite(right_site_id, "robotiq_right_pad")

    # If updating state from real robot, wait up to 1.0s for the initial configuration
    if args.update_state and bridge is not None:
        print("[SETUP] Waiting for initial robot joint telemetry...")
        init_qpos, init_qvel = bridge.wait_for_new_state(timeout=1.0)
        if init_qpos is not None:
            synchronizer.set_state(data, init_qpos, init_qvel, forward=True)
            print(f"[SETUP] Successfully initialized to real robot state: {np.round(init_qpos, 3)}")
        else:
            print("[WARN] No state received within 1s; continuing with default home pose.")

    # 4. Resolve Anchor Target Points
    p_left_init = data.site_xpos[left_site_id].copy()
    p_right_init = data.site_xpos[right_site_id].copy()

    if args.left_point is not None and args.right_point is not None:
        anchor_left_pos = np.array(args.left_point, dtype=float)
        anchor_right_pos = np.array(args.right_point, dtype=float)
        mode_desc = f"Custom Anchor Points:\n   - Left:  {np.round(anchor_left_pos, 3)} m\n   - Right: {np.round(anchor_right_pos, 3)} m"
    else:
        anchor_left_pos = p_left_init
        anchor_right_pos = p_right_init
        mode_desc = f"Auto (Current Finger Locations):\n   - Left:  {np.round(anchor_left_pos, 3)} m\n   - Right: {np.round(anchor_right_pos, 3)} m"

    target_left = StaticObject(ObjectState(position=anchor_left_pos), name="anchor_left")
    target_right = StaticObject(ObjectState(position=anchor_right_pos), name="anchor_right")

    # 5. Virtual Mechanism Coupling: Two TanhSprings + LinearDampers
    conn_left = VirtualConnection(
        source=robot_left_pad,
        target=target_left,
        components=[
            TanhSpring(stiffness=args.stiffness, max_force=args.max_force),
            LinearDamper(damping=args.damping),
        ],
        name="left_finger_connection",
    )
    conn_right = VirtualConnection(
        source=robot_right_pad,
        target=target_right,
        components=[
            TanhSpring(stiffness=args.stiffness, max_force=args.max_force),
            LinearDamper(damping=args.damping),
        ],
        name="right_finger_connection",
    )
    mechanism = VirtualMechanism([conn_left, conn_right])

    finger_axis = anchor_right_pos - anchor_left_pos
    finger_axis /= np.linalg.norm(finger_axis)

    print("\n==================================================================")
    print(" Franka FR3 Robotiq Finger Axis Compliant Rotation")
    print(f" - Anchor Mode: {mode_desc}")
    print(f" - Finger Axis Unit Vector: {np.round(finger_axis, 3)}")
    print(f" - Spring: TanhSpring(K={args.stiffness:.0f} N/m, F_max={args.max_force:.0f} N)")
    print(f" - Damper: LinearDamper(D={args.damping:.0f} N*s/m)")
    print(f" - Hardware Mode: {'ENABLED (1 kHz Lockstep)' if args.update_state else 'DISABLED (Pure Simulation)'}")
    print(f" - QoS Reliability: {'RELIABLE' if args.reliable else 'BEST_EFFORT'} (depth=1)")
    print(f" - Mode: {'HEADLESS' if args.headless else 'PASSIVE VIEWER'}")
    print("==================================================================\n")

    ee_body_id = model.body("fr3_link7").id
    dt = model.opt.timestep

    def step_iteration(current_sim_time: float):
        # A. If hardware mode: receive real robot state
        if args.update_state and bridge is not None:
            new_q, new_dq = bridge.get_latest_state()
            if new_q is not None:
                synchronizer.set_state(data, new_q, new_dq, forward=True)

        # B. Reset applied forces and compute Virtual Mechanism
        data.qfrc_applied[:] = 0.0
        mechanism.apply(model, data)

        # C. In simulation mode: apply external disturbance to demonstrate compliant rotation
        if not args.update_state and (args.force_start <= current_sim_time <= args.force_start + args.force_duration):
            # Apply torque strictly around the finger axis + slight off-axis force
            tau_axis = args.pert_torque * finger_axis
            f_push = args.pert_force * np.array([0.0, 0.0, 1.0])
            mujoco.mj_applyFT(
                model,
                data,
                f_push,
                tau_axis,
                data.site_xpos[left_site_id],
                ee_body_id,
                data.qfrc_applied,
            )

        # D. Extract torques and publish back to robot immediately
        if args.publish_torques or args.publish_state:
            vmc_torques = np.array([data.qfrc_applied[adr] for adr in synchronizer.qvel_indices], dtype=float)
            if bridge is not None:
                bridge.publish_now(data, torques=vmc_torques if args.publish_torques else None)

        # E. Step MuJoCo physics (with gravity compensation)
        data.qfrc_applied[:] += data.qfrc_bias[:]
        mujoco.mj_step(model, data)

    # 6. Execution Loop
    if args.headless:
        sim_time = 0.0
        t_start = time.perf_counter()
        print(f"[INFO] Running headless simulation for {args.duration if args.duration > 0 else 'infinite'} seconds...")
        try:
            while args.duration <= 0 or sim_time < args.duration:
                if args.update_state and bridge is not None:
                    # Lockstep: wait for next packet
                    q, dq = bridge.wait_for_new_state(timeout=0.005)
                    if q is not None:
                        synchronizer.set_state(data, q, dq, forward=True)
                        step_iteration(sim_time)
                        sim_time += dt
                else:
                    # Wall-clock pacing
                    wall_time = time.perf_counter() - t_start
                    if wall_time - sim_time > 0.1:
                        sim_time = wall_time
                    while sim_time < wall_time and (args.duration <= 0 or sim_time < args.duration):
                        step_iteration(sim_time)
                        sim_time += dt
                    time.sleep(0.0002)
        except KeyboardInterrupt:
            print("\n[INFO] Headless run interrupted by user.")
    else:
        # Passive viewer with real-time spring visualization
        sim_time = 0.0
        t_start = time.perf_counter()
        with viewer.launch_passive(model, data) as v:
            print("[INFO] Passive viewer active. Double-right-click and drag the robot or gripper fingers!")
            while v.is_running() and (args.duration <= 0 or sim_time < args.duration):
                if args.update_state and bridge is not None:
                    # Lockstep with hardware: step on incoming packets
                    q, dq = bridge.wait_for_new_state(timeout=0.002)
                    if q is not None:
                        synchronizer.set_state(data, q, dq, forward=True)
                        step_iteration(sim_time)
                        sim_time += dt
                else:
                    # Simulation mode: wall-clock paced physics
                    wall_time = time.perf_counter() - t_start
                    if wall_time - sim_time > 0.1:
                        sim_time = wall_time
                    while sim_time < wall_time:
                        step_iteration(sim_time)
                        sim_time += dt

                # Visualize springs, anchor points, and the finger rotation axis
                render_mechanism_springs(v.user_scn, mechanism, model, data, radius=0.004)
                # Draw the rotation axis line between the two anchor points
                draw_capsule_line(v.user_scn, anchor_left_pos, anchor_right_pos, radius=0.002, rgba=[0.8, 0.8, 0.2, 0.5])
                v.sync()
                time.sleep(0.001)

    if bridge is not None:
        bridge.stop()
    print("[INFO] Execution completed cleanly.")


if __name__ == "__main__":
    main()

