#!/usr/bin/env python3
"""Franka FR3 with Massless Targets & Rotational Spring using ROS 2 Integration.

Features:
- Connects FR3 End-Effector to a massless spatial frame with 3D rotational and translational springs.
- Connects FR3 Elbow to a massless spatial point with a nullspace guidance spring.
- Configurable ROS 2 Telemetry Toggles:
  1) --publish-state: Publishes simulated/synced robot joint states to ROS.
  2) --update-state: Subscribes and updates MuJoCo robot state from ROS (/robot/joint_states).
  3) --publish-torques: Publishes computed VMC joint torques to ROS (/mujoco/robot/torques).
- Safety Validation:
  --publish-torques MUST be activated in conjunction with --update-state, otherwise an error is raised.
- Execution Order:
  Whenever incoming robot state is received, the scene is updated immediately before computing
  and publishing the next state/torques. If no state is received, native MuJoCo simulation progresses uninterrupted.
- Can run with passive viewer or headless (--headless).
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
    LinearSpring,
    MuJoCoBody,
    MuJoCoSite,
    ObjectState,
    RobotROSBridge,
    RobotStateSynchronizer,
    RotationalDamper,
    RotationalSpring,
    StaticObject,
    VirtualConnection,
    VirtualMechanism,
    draw_spring_damper,
    resolve_menagerie_path,
)


def load_fr3_model(menagerie_path: Path) -> mujoco.MjModel:
    """Loads Menagerie FR3 scene with native attachment_site as TCP."""
    scene_xml = menagerie_path / "franka_fr3" / "scene.xml"
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION
    return model


def draw_visuals(
    scene: mujoco.MjvScene,
    p_ee: np.ndarray,
    p_ee_target: np.ndarray,
    p_elbow: np.ndarray,
    p_elbow_target: np.ndarray,
) -> None:
    """Draws target point spheres and dynamic color-coded spring connections in the viewer."""
    draw_spring_damper(scene, p_ee, p_ee_target, radius=0.004, anchor_rgba=[0.1, 0.9, 0.2, 0.8])
    draw_spring_damper(scene, p_elbow, p_elbow_target, radius=0.0035, anchor_rgba=[0.2, 0.6, 1.0, 0.8])


def main():
    parser = argparse.ArgumentParser(description="Franka FR3 ROS 2 Virtual Mechanism Example")
    # Three core ROS toggles
    parser.add_argument("--publish-state", action="store_true", help="1) Publish robot state to ROS (/mujoco/robot/joint_states)")
    parser.add_argument("--update-state", action="store_true", help="2) Update MuJoCo robot state from ROS (/robot/joint_states)")
    parser.add_argument("--publish-torques", action="store_true", help="3) Publish computed VMC torques through ROS (/mujoco/robot/torques)")
    parser.add_argument("--reliable", action="store_true", help="Use RELIABLE QoS instead of default BEST_EFFORT")

    # Execution and physical options
    parser.add_argument("--headless", action="store_true", help="Run headless without viewer (default: viewer active)")
    parser.add_argument("--duration", type=float, default=0.0, help="Max duration in seconds when running headless")
    parser.add_argument("--sub-topic", "--topic", dest="sub_topic", type=str, default="/robot/joint_states", help="Topic to receive robot states (default: /robot/joint_states)")
    parser.add_argument("--pub-state-topic", type=str, default="/mujoco/robot/joint_states", help="Topic to publish robot states")
    parser.add_argument("--pub-torque-topic", type=str, default="/mujoco/robot/torques", help="Topic to publish computed torques")
    parser.add_argument("--pub-rate", type=float, default=100.0, help="Publish rate in Hz")
    parser.add_argument("--stiffness-pos", type=float, default=600.0, help="EE position stiffness (N/m)")
    parser.add_argument("--damping-pos", type=float, default=45.0, help="EE linear damping (N*s/m)")
    parser.add_argument("--stiffness-rot", type=float, default=40.0, help="EE rotational stiffness (N*m/rad)")
    parser.add_argument("--damping-rot", type=float, default=4.0, help="EE rotational damping (N*m*s/rad)")
    parser.add_argument(
        "--timestep",
        type=float,
        default=0.001,
        help="Simulation physics timestep in seconds (default: 0.001 s, i.e. 1000 Hz matching Franka FCI)",
    )
    args = parser.parse_args()

    # Crucial Validation Rule: publishing torques requires receiving robot states
    if args.publish_torques and not args.update_state:
        raise ValueError(
            "Configuration error: --publish-torques requires --update-state to be enabled. "
            "Streaming physical VMC torques to a robot controller requires live telemetry feedback."
        )

    menagerie_path = resolve_menagerie_path()
    model = load_fr3_model(menagerie_path)
    model.opt.timestep = args.timestep
    data = mujoco.MjData(model)

    if model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    # 1. State Synchronizer and ROS Bridge
    synchronizer = RobotStateSynchronizer(model)
    sub_topic = args.sub_topic if args.update_state else None
    pub_state = args.pub_state_topic if args.publish_state else None
    pub_torque = args.pub_torque_topic if args.publish_torques else None

    bridge = RobotROSBridge(
        synchronizer=synchronizer,
        sub_topic=sub_topic,
        pub_state_topic=pub_state,
        pub_torque_topic=pub_torque,
        pub_rate_hz=0.0,
        node_name="fr3_ros_points_rotational",
        reliable=args.reliable,
    )
    bridge.start()

    # 2. Handles for End-Effector site and Elbow body (connect EE to attachment_site)
    ee_site_id = model.site("attachment_site").id
    robot_ee = MuJoCoSite(ee_site_id, "attachment_site")

    elbow_id = next(
        model.body(name).id
        for name in ["fr3_link4", "link4"]
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) != -1
    )
    robot_elbow = MuJoCoBody(elbow_id, "robot_elbow")

    # 3. Massless targets in space
    rot_roll_45 = np.array([
        [1.0, 0.0, 0.0],
        [0.0, np.cos(np.pi / 4), -np.sin(np.pi / 4)],
        [0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)],
    ])
    ee_target_pos = np.array([0.45, 0.0, 0.40])
    target_ee = StaticObject(
        ObjectState(position=ee_target_pos, rotation=rot_roll_45),
        name="target_ee_massless",
    )

    elbow_target_pos = np.array([0.15, 0.25, 0.50])
    target_elbow = StaticObject(
        ObjectState(position=elbow_target_pos),
        name="target_elbow_massless",
    )

    # 4. Virtual Mechanism Coupling
    ee_connection = VirtualConnection(
        source=robot_ee,
        target=target_ee,
        components=[
            LinearSpring(stiffness=args.stiffness_pos),
            LinearDamper(damping=args.damping_pos),
            RotationalSpring(stiffness=args.stiffness_rot),
            RotationalDamper(damping=args.damping_rot),
        ],
        name="ee_coupling",
    )
    elbow_connection = VirtualConnection(
        source=robot_elbow,
        target=target_elbow,
        components=[
            LinearSpring(stiffness=150.0),
            LinearDamper(damping=15.0),
        ],
        name="elbow_coupling",
    )
    mechanism = VirtualMechanism([ee_connection, elbow_connection])

    print("\n==================================================================")
    print(" Franka FR3 ROS 2 Virtual Mechanism Example")
    print(f" - 1) Publish Robot State:  {'ENABLED (' + str(pub_state) + ')' if args.publish_state else 'DISABLED'}")
    print(f" - 2) Update Robot State:   {'ENABLED (' + str(sub_topic) + ')' if args.update_state else 'DISABLED'}")
    print(f" - 3) Publish VMC Torques:  {'ENABLED (' + str(pub_torque) + ')' if args.publish_torques else 'DISABLED'}")
    print(f" - Mode:                    {'HEADLESS' if args.headless else 'PASSIVE VIEWER'}")
    print("==================================================================\n")

    dt = model.opt.timestep

    def step_iteration():
        # A. Whenever incoming state is received, update MuJoCo scene before computing torques
        if args.update_state:
            bridge.apply_incoming_state(data, forward=True)

        # B. Compute Virtual Mechanism forces & torques
        data.qfrc_applied[:] = 0.0
        mechanism.apply(model, data)

        # C. Extract computed VMC torques
        vmc_torques = np.array([data.qfrc_applied[adr] for adr in synchronizer.qvel_indices], dtype=float)

        # D. Publish state/torques to ROS immediately
        if args.publish_state or args.publish_torques:
            bridge.publish_now(data, torques=vmc_torques if args.publish_torques else None)

        # E. Step physical simulation (with gravity bias compensation across all bodies)
        data.qfrc_applied[:] += data.qfrc_bias[:]
        mujoco.mj_step(model, data)

    if args.headless:
        t_start = time.perf_counter()
        sim_time = 0.0
        while args.duration <= 0 or sim_time < args.duration:
            if args.update_state:
                q, dq = bridge.wait_for_new_state(timeout=0.005)
                if q is not None:
                    synchronizer.set_state(data, q, dq, forward=True)
                    step_iteration()
                    sim_time += dt
            else:
                wall_time = time.perf_counter() - t_start
                if wall_time - sim_time > 0.1:
                    sim_time = wall_time
                while sim_time < wall_time and (args.duration <= 0 or sim_time < args.duration):
                    step_iteration()
                    sim_time += dt
                time.sleep(0.0002)
        print("[INFO] Headless ROS run completed.")
    else:
        t_start = time.perf_counter()
        sim_time = 0.0
        with viewer.launch_passive(model, data) as v:
            while v.is_running() and (args.duration <= 0 or sim_time < args.duration):
                if args.update_state:
                    q, dq = bridge.wait_for_new_state(timeout=0.002)
                    if q is not None:
                        synchronizer.set_state(data, q, dq, forward=True)
                        step_iteration()
                        sim_time += dt
                else:
                    wall_time = time.perf_counter() - t_start
                    if wall_time - sim_time > 0.1:
                        sim_time = wall_time
                    while sim_time < wall_time:
                        step_iteration()
                        sim_time += dt

                with v.lock():
                    v.user_scn.ngeom = 0
                    draw_visuals(
                        v.user_scn,
                        p_ee=data.site_xpos[ee_site_id],
                        p_ee_target=target_ee.state(model, data).position,
                        p_elbow=data.xpos[elbow_id],
                        p_elbow_target=target_elbow.state(model, data).position,
                    )
                v.sync()
                time.sleep(0.001)


if __name__ == "__main__":
    main()

