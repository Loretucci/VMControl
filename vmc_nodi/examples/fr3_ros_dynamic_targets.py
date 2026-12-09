#!/usr/bin/env python3
"""Franka FR3 ROS 2 Virtual Mechanism with Dynamic Targets updated via ROS 2.

Features:
- Same structure and toggles as fr3_ros_points_rotational.py:
  1) --publish-state: Publishes robot joint states to ROS (/mujoco/robot/joint_states).
  2) --update-state: Updates MuJoCo robot state from live ROS telemetry (/robot/joint_states).
  3) --publish-torques: Publishes computed VMC joint torques to ROS (/mujoco/robot/torques).
- Safety validation: --publish-torques requires --update-state.
- Dynamic Targets via ROS 2:
  * Listens on /vmc/target_ee_pose (std_msgs/msg/Float64MultiArray):
    - 3 floats: [x, y, z] position
    - 6 floats: [x, y, z, roll, pitch, yaw] (in radians)
    - 7 floats: [x, y, z, qx, qy, qz, qw] (quaternion)
  * Listens on /vmc/target_elbow_pos (std_msgs/msg/Float64MultiArray):
    - 3 floats: [x, y, z] position
- When target messages arrive, the virtual mechanism targets immediately update, and the robot
  compliantly glides to track the new pose.
- Can run with passive viewer or headless (--headless).
"""

import argparse
from pathlib import Path
import sys
import threading
import time

# Ensure project root is in sys.path
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import mujoco
from mujoco import viewer
import numpy as np

from std_msgs.msg import Float64MultiArray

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


def euler_to_rotation_matrix(r: float, p: float, y: float) -> np.ndarray:
    """Computes 3x3 rotation matrix from Roll-Pitch-Yaw (XYZ intrinsic / ZYX extrinsic)."""
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def quat_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
    """Converts [qx, qy, qz, qw] to 3x3 rotation matrix."""
    qx, qy, qz, qw = q
    return np.array([
        [1.0 - 2.0 * (qy**2 + qz**2), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
        [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx**2 + qz**2), 2.0 * (qy * qz - qx * qw)],
        [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx**2 + qy**2)],
    ])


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
    parser = argparse.ArgumentParser(description="Franka FR3 ROS 2 Dynamic Targets Example")
    parser.add_argument("--publish-state", action="store_true", help="1) Publish robot state to ROS")
    parser.add_argument("--update-state", action="store_true", help="2) Update MuJoCo robot state from ROS")
    parser.add_argument("--publish-torques", action="store_true", help="3) Publish computed VMC torques through ROS")
    parser.add_argument("--reliable", action="store_true", help="Use RELIABLE QoS instead of default BEST_EFFORT")
    parser.add_argument("--headless", action="store_true", help="Run in headless mode without viewer")
    parser.add_argument("--duration", type=float, default=0.0, help="Max duration in seconds if headless")
    parser.add_argument("--sub-topic", "--topic", dest="sub_topic", type=str, default="/robot/joint_states", help="Topic to receive robot states (default: /robot/joint_states)")
    parser.add_argument("--pub-state-topic", type=str, default="/mujoco/robot/joint_states", help="Topic to publish robot states")
    parser.add_argument("--pub-torque-topic", type=str, default="/mujoco/robot/torques", help="Topic to publish torques")
    parser.add_argument("--ee-target-topic", type=str, default="/vmc/target_ee_pose", help="Topic to update EE target pose")
    parser.add_argument("--elbow-target-topic", type=str, default="/vmc/target_elbow_pos", help="Topic to update elbow target position")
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

    # Validation: --publish-torques requires --update-state
    if args.publish_torques and not args.update_state:
        raise ValueError(
            "Configuration error: --publish-torques requires --update-state to be enabled."
        )

    menagerie_path = resolve_menagerie_path()
    model = load_fr3_model(menagerie_path)
    model.opt.timestep = args.timestep
    data = mujoco.MjData(model)

    if model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    # 1. State Synchronizer and Bridge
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
        node_name="fr3_ros_dynamic_targets",
        reliable=args.reliable,
    )
    bridge.start()

    # 2. Handles for robot bodies (connect EE to attachment_site)
    ee_site_id = model.site("attachment_site").id
    robot_ee = MuJoCoSite(ee_site_id, "attachment_site")
    elbow_id = next(
        model.body(name).id
        for name in ["fr3_link4", "link4"]
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) != -1
    )
    robot_elbow = MuJoCoBody(elbow_id, "robot_elbow")

    # 3. Dynamic target objects
    target_lock = threading.Lock()
    cur_ee_pos = np.array([0.45, 0.0, 0.40])
    cur_ee_rot = np.eye(3)
    cur_elbow_pos = np.array([0.15, 0.25, 0.50])

    target_ee = StaticObject(
        ObjectState(position=cur_ee_pos, rotation=cur_ee_rot),
        name="target_ee_dynamic",
    )
    target_elbow = StaticObject(
        ObjectState(position=cur_elbow_pos),
        name="target_elbow_dynamic",
    )

    # 4. Attach Dynamic Target Subscriptions to bridge ROS node
    if bridge.node is not None:
        def _ee_target_cb(msg):
            nonlocal cur_ee_pos, cur_ee_rot
            arr = np.asarray(msg.data, dtype=float)
            with target_lock:
                if len(arr) >= 3:
                    cur_ee_pos = arr[:3].copy()
                if len(arr) == 6:
                    cur_ee_rot = euler_to_rotation_matrix(arr[3], arr[4], arr[5])
                elif len(arr) >= 7:
                    cur_ee_rot = quat_to_rotation_matrix(arr[3:7])
                target_ee.set_state(ObjectState(position=cur_ee_pos, rotation=cur_ee_rot))
            print(f"[ROS2] Updated EE Target -> Pos: {np.round(cur_ee_pos, 3)}")

        def _elbow_target_cb(msg):
            nonlocal cur_elbow_pos
            arr = np.asarray(msg.data, dtype=float)
            if len(arr) >= 3:
                with target_lock:
                    cur_elbow_pos = arr[:3].copy()
                    target_elbow.set_state(ObjectState(position=cur_elbow_pos))
                print(f"[ROS2] Updated Elbow Target -> Pos: {np.round(cur_elbow_pos, 3)}")

        bridge.node.create_subscription(Float64MultiArray, args.ee_target_topic, _ee_target_cb, 10)
        bridge.node.create_subscription(Float64MultiArray, args.elbow_target_topic, _elbow_target_cb, 10)
        print(f"[ROS2 Bridge] Subscribed to dynamic EE targets on: {args.ee_target_topic} (Float64MultiArray)")
        print(f"[ROS2 Bridge] Subscribed to dynamic Elbow targets on: {args.elbow_target_topic} (Float64MultiArray)")

    # 5. Virtual Mechanism Coupling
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
    print(" Franka FR3 ROS 2 Dynamic Targets Example")
    print(f" - EE Target Topic:     {args.ee_target_topic} ([x,y,z] or [x,y,z,r,p,y])")
    print(f" - Elbow Target Topic:  {args.elbow_target_topic} ([x,y,z])")
    print(" - Command Tip:")
    print(f"   ros2 topic pub --once {args.ee_target_topic} std_msgs/msg/Float64MultiArray \"{{data: [0.50, 0.15, 0.35]}}\"")
    print("==================================================================\n")

    dt = model.opt.timestep

    def step_iteration():
        if args.update_state:
            bridge.apply_incoming_state(data, forward=True)

        data.qfrc_applied[:] = 0.0
        mechanism.apply(model, data)

        vmc_torques = np.array([data.qfrc_applied[adr] for adr in synchronizer.qvel_indices], dtype=float)

        if args.publish_state or args.publish_torques:
            bridge.publish_now(data, torques=vmc_torques if args.publish_torques else None)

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
        print("[INFO] Headless run completed.")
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

                with target_lock:
                    p_t_ee = cur_ee_pos.copy()
                    p_t_el = cur_elbow_pos.copy()
                with v.lock():
                    v.user_scn.ngeom = 0
                    draw_visuals(
                        v.user_scn,
                        p_ee=data.site_xpos[ee_site_id],
                        p_ee_target=p_t_ee,
                        p_elbow=data.xpos[elbow_id],
                        p_elbow_target=p_t_el,
                    )
                v.sync()
                time.sleep(0.001)


if __name__ == "__main__":
    main()

