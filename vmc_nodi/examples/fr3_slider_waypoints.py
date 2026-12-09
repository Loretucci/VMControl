#!/usr/bin/env python3
"""Franka FR3 Virtual Slider & Dynamic Waypoint Following with Virtual Model Control (VMC).

Features:
- Robot & Scene: Franka FR3 loaded automatically using mujoco_vmc.load_env("scene_waypoints.xml").
- ROS 2 Bridge: Uses general RobotROSBridge to publish MuJoCo robot state to /mujoco/robot/joint_states
  by default, and listen for dynamic 3D waypoints on /vmc/waypoints.
- Virtual Slider: By default moves in ONCE mode (from first sphere to last sphere without looping).
- Dynamic Path Adaptation: If new waypoint positions arrive via ROS 2 (e.g. 2 endpoints [start, goal]),
  the first and last spheres update, and the slider automatically moves to the closest point on the
  new path and smoothly continues motion towards the destination.
- Saturating Spring & Damper: TanhSpring and LinearDamper couple the end-effector to the slider.
  Error-gating prevents the slider from outrunning the robot.
"""

import argparse
from pathlib import Path
import sys
import time
from typing import Sequence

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
    ObjectState,
    RobotROSBridge,
    RobotStateSynchronizer,
    StaticObject,
    TanhSpring,
    TraversalOrder,
    VirtualConnection,
    VirtualMechanism,
    VirtualSlider,
    draw_spring_damper,
    load_env,
)


def get_site_point_jacobian(
    model: mujoco.MjModel, data: mujoco.MjData, site_id: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes world position, translational Jacobian, and current linear velocity of a site."""
    point = data.site_xpos[site_id].copy()
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
    vel = jacp @ data.qvel
    return point, jacp, vel


def draw_connecting_path(
    scene: mujoco.MjvScene,
    waypoints: Sequence[np.ndarray],
    order: TraversalOrder,
    num_mocap_spheres: int = 4,
    line_color: tuple[float, float, float, float] = (0.0, 0.85, 0.9, 0.35),
    sphere_color: tuple[float, float, float, float] = (0.0, 0.85, 0.9, 0.45),
    line_radius: float = 0.003,
    sphere_radius: float = 0.035,
) -> None:
    """Renders line segments and extra waypoint spheres in the viewer."""
    if len(waypoints) < 2:
        return

    n = len(waypoints)
    num_segments = n if order == TraversalOrder.LOOP else n - 1

    # 1. Render connecting line capsules between waypoints
    for i in range(num_segments):
        if scene.ngeom >= scene.maxgeom:
            break

        p1 = waypoints[i]
        p2 = waypoints[(i + 1) % n]
        disp = p2 - p1
        length = float(np.linalg.norm(disp))
        if length < 1e-4:
            continue

        midpoint = (p1 + p2) / 2.0
        z_axis = disp / length

        ref = np.array([1.0, 0.0, 0.0]) if abs(z_axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        x_axis = np.cross(ref, z_axis)
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        mat = np.column_stack([x_axis, y_axis, z_axis]).flatten()

        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom],
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            size=np.array([line_radius, length / 2.0, 0.0]),
            pos=midpoint,
            mat=mat,
            rgba=np.asarray(line_color, dtype=np.float32),
        )
        scene.ngeom += 1

    # 2. Render visual spheres for any waypoints exceeding the pre-allocated mocap bodies
    for i in range(num_mocap_spheres, n):
        if scene.ngeom >= scene.maxgeom:
            break
        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom],
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=np.array([sphere_radius, 0.0, 0.0]),
            pos=waypoints[i],
            mat=np.eye(3).flatten(),
            rgba=np.asarray(sphere_color, dtype=np.float32),
        )
        scene.ngeom += 1


class WaypointSubscriber:
    """Subscribes to dynamic 3D waypoints as std_msgs/msg/Float64MultiArray."""

    def __init__(self, node, topic: str, slider: VirtualSlider) -> None:
        from std_msgs.msg import Float64MultiArray
        self.slider = slider
        self.sub = node.create_subscription(Float64MultiArray, topic, self._cb, 10)

    def _cb(self, msg) -> None:
        data = np.array(msg.data, dtype=float)
        if len(data) == 6:
            p_start = data[:3]
            p_end = data[3:6]
            self.slider.update_endpoints(first_pos=p_start, last_pos=p_end, snap_to_closest=True)
            print(f"[ROS2 Waypoint] Updated path endpoints: start={p_start}, goal={p_end} (snapped to path)")
        elif len(data) == 3:
            idx = self.slider.next_idx
            self.slider.update_waypoint(idx, data, snap_to_closest=True)
            print(f"[ROS2 Waypoint] Updated waypoint {idx} to {data} (snapped to path)")
        elif len(data) == 4:
            idx = int(data[0])
            pos = data[1:4]
            self.slider.update_waypoint(idx, pos, snap_to_closest=True)
            print(f"[ROS2 Waypoint] Updated waypoint {idx} to {pos} (snapped to path)")
        elif len(data) >= 6 and len(data) % 3 == 0:
            pts = data.reshape(-1, 3)
            self.slider.update_waypoints(pts, snap_to_closest=True)
            print(f"[ROS2 Waypoint] Updated full path with {len(pts)} waypoints (snapped to path)")


def main():
    parser = argparse.ArgumentParser(description="Franka FR3 Virtual Slider Waypoint Follower")
    parser.add_argument("--speed", type=float, default=0.12, help="Nominal slider speed in m/s (default: 0.12)")
    parser.add_argument(
        "--order",
        type=str,
        default="once",
        choices=["once", "loop", "ping_pong"],
        help="Waypoint traversal order: 'once' (stops at last sphere), 'loop', 'ping_pong' (default: once)",
    )
    parser.add_argument("--perturb", action="store_true", help="Simulate dynamic shifting of sphere locations")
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
        "--waypoint-topic",
        type=str,
        default="/vmc/waypoints",
        help="ROS 2 topic name for dynamic waypoints (default: /vmc/waypoints)",
    )
    parser.add_argument(
        "--state-pub-topic",
        type=str,
        default="/mujoco/robot/joint_states",
        help="ROS 2 topic to publish robot joint states (default: /mujoco/robot/joint_states)",
    )
    parser.add_argument(
        "--disable-state-pub",
        action="store_true",
        help="Disable automatic publishing of robot state to ROS 2",
    )
    parser.add_argument(
        "--torque-pub-topic",
        type=str,
        default="/mujoco/robot/torques",
        help="ROS 2 topic to publish computed robot joint torques (default: /mujoco/robot/torques)",
    )
    parser.add_argument(
        "--publish-torques",
        action="store_true",
        help="Enable publishing computed robot joint torques to ROS 2",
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

    # 1. Load Scene with Waypoints and Slider Mocap Bodies
    # Automatically resolves Menagerie and custom packaged environments
    model = load_env("scene_waypoints.xml")
    model.opt.timestep = args.timestep
    data = mujoco.MjData(model)

    # Disable built-in position actuators to allow pure torque control
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION

    # 2. Resolve End-Effector Site (attachment_site)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    if site_id == -1:
        raise ValueError("Site 'attachment_site' not found in model.")
    ee = MuJoCoSite(site_id, "attachment_site")

    # 3. Resolve Mocap IDs for Slider Marker and Waypoints
    slider_mocap_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "slider_marker")
    if slider_mocap_body == -1:
        raise ValueError("Body 'slider_marker' not found in model.")
    slider_mocap_id = model.body_mocapid[slider_mocap_body]

    wp_mocap_ids = []
    i = 0
    while True:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"wp_{i}")
        if bid == -1:
            break
        wp_mocap_ids.append(model.body_mocapid[bid])
        i += 1

    if len(wp_mocap_ids) < 2:
        raise ValueError("Expected at least 2 waypoint mocap bodies in scene_waypoints.xml.")

    initial_waypoints = [data.mocap_pos[m_id].copy() for m_id in wp_mocap_ids]

    # 4. Instantiate Virtual Slider (non-looping ONCE mode by default)
    traversal_order = TraversalOrder(args.order)
    slider = VirtualSlider(
        initial_waypoints,
        speed=args.speed,
        order=traversal_order,
        arrival_threshold=0.015,
        lag_tolerance=0.04,
    )

    # 5. Initialize Selective Robot State Synchronizer and General ROS 2 Bridge
    synchronizer = RobotStateSynchronizer(model)
    pub_state_topic = None if args.disable_state_pub else args.state_pub_topic
    pub_torque_topic = args.torque_pub_topic if args.publish_torques else None

    sub_topic = args.topic if args.update_state else None
    bridge = RobotROSBridge(
        synchronizer=synchronizer,
        sub_topic=sub_topic,
        pub_state_topic=pub_state_topic,
        pub_torque_topic=pub_torque_topic,
        pub_rate_hz=50.0,
        reliable=args.reliable,
    )
    bridge.start()

    if bridge.node is not None:
        waypoint_sub = WaypointSubscriber(bridge.node, args.waypoint_topic, slider)

    # 6. Configure End-Effector Virtual Model Control Components
    ee_spring = TanhSpring(stiffness=650.0, max_force=75.0)
    ee_damper = LinearDamper(damping=40.0)
    slider_object = StaticObject(
        ObjectState(slider.pos, linear_velocity=slider.vel),
        name="slider",
    )
    slider_connection = VirtualConnection(
        ee,
        slider_object,
        [ee_spring, ee_damper],
        name="slider_tracking",
    )
    mechanism = VirtualMechanism([slider_connection])

    print(f"\n==================================================================")
    print(f" Franka FR3 Virtual Slider Waypoint Follower (VMC)")
    print(f" - Speed: {args.speed:.2f} m/s | Order: {args.order.upper()} (non-looping)")
    print(f" - Number of Waypoints: {len(initial_waypoints)}")
    print(f" - Spring: TanhSpring(k=650 N/m, F_max=75 N) | Damper: LinearDamper(d=40 Ns/m)")
    print(f" - State Publishing: {pub_state_topic or 'DISABLED'} (JointState @ 50 Hz)")
    print(f" - Torque Publishing: {pub_torque_topic or 'DISABLED'} (Float64MultiArray @ 50 Hz)")
    print(f" - Waypoint Listening: {args.waypoint_topic} (Float64MultiArray)")
    print(f" - Tip: Publish 2 points [start_x,y,z, goal_x,y,z] to dynamically update endpoints!")
    print(f"==================================================================\n")

    dt = model.opt.timestep

    if model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)

    # Place the slider initially at first waypoint
    data.mocap_pos[slider_mocap_id] = slider.pos
    last_wp_positions = [data.mocap_pos[m_id].copy() for m_id in wp_mocap_ids]

    def step_iteration():
        # 0. Synchronize with real robot state if requested (lockstep)
        if args.update_state:
            bridge.wait_for_new_state(timeout=0.01)
            bridge.apply_incoming_state(data, forward=True)

        # A. Bidirectional sync between viewer mocap spheres and slider waypoints
        slider_wps = slider.waypoints
        for idx, m_id in enumerate(wp_mocap_ids):
            if idx < len(slider_wps):
                target_wp = slider_wps[idx]
                current_mocap = data.mocap_pos[m_id]

                # 1. Did ROS 2 (or slider update) change this waypoint?
                if np.linalg.norm(target_wp - last_wp_positions[idx]) > 1e-4:
                    data.mocap_pos[m_id] = target_wp
                    last_wp_positions[idx] = target_wp.copy()
                # 2. Did the user drag this mocap sphere with mouse in viewer?
                elif np.linalg.norm(current_mocap - last_wp_positions[idx]) > 1e-4:
                    slider.update_waypoint(idx, current_mocap, snap_to_closest=True)
                    last_wp_positions[idx] = current_mocap.copy()
            else:
                # Hide unused mocap spheres beneath ground plane
                data.mocap_pos[m_id] = np.array([0.0, 0.0, -10.0])

        # B. Optional: programmatic perturbation to demonstrate live dynamic updating
        if args.perturb:
            t = data.time
            offset = np.array([0.06 * np.sin(1.2 * t), 0.08 * np.cos(1.0 * t), 0.04 * np.sin(2.0 * t)])
            perturbed_wp1 = initial_waypoints[1] + offset
            slider.update_waypoint(1, perturbed_wp1, snap_to_closest=True)
            data.mocap_pos[wp_mocap_ids[1]] = perturbed_wp1
            last_wp_positions[1] = perturbed_wp1.copy()

        # C. Evaluate End-Effector Kinematics
        pos_ee, jac_ee, vel_ee = get_site_point_jacobian(model, data, site_id)

        # D. Advance the Virtual Slider (with error-gating based on EE position)
        slider_pos, slider_vel = slider.step(dt, ee_pos=pos_ee)
        data.mocap_pos[slider_mocap_id] = slider_pos
        slider_object.set_state(ObjectState(slider_pos, linear_velocity=slider_vel))

        # E. Compute enabled connection forces and add gravity compensation
        data.qfrc_applied[:] = 0.0
        mechanism.apply(model, data)

        # F. Publish robot state (and optional torques) to ROS 2 via general bridge
        if args.update_state and args.publish_torques:
            vmc_torques = np.array([data.qfrc_applied[adr] for adr in synchronizer.qvel_indices], dtype=float)
            bridge.publish_now(data, torques=vmc_torques)
        else:
            bridge.publish(data)

        data.qfrc_applied[:] += data.qfrc_bias[:]

        # G. Forward physics integration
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
                    step_iteration()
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
                    step_iteration()
                    sim_time += dt

                # Sync viewer at 60 Hz
                if wall_time - last_render >= render_interval:
                    if v.user_scn is not None:
                        with v.lock():
                            v.user_scn.ngeom = 0
                            draw_connecting_path(
                                v.user_scn,
                                slider.waypoints,
                                traversal_order,
                                num_mocap_spheres=len(wp_mocap_ids),
                            )
                            pos_ee_now = data.site_xpos[site_id]
                            draw_spring_damper(
                                v.user_scn,
                                p_source=pos_ee_now,
                                p_target=slider.pos,
                                radius=0.004,
                                max_extension=0.08,
                                draw_anchor=False,
                            )
                    v.sync()
                    last_render = wall_time
                else:
                    time.sleep(0.0002)


if __name__ == "__main__":
    main()
