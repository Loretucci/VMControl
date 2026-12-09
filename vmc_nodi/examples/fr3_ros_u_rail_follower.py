#!/usr/bin/env python3
"""Franka FR3 U-Shaped Rail Follower with Constant Velocity Mass & Counter-Force Perturbation.

Features:
- Dynamically generates a U-shaped rail in 3D space starting from the robot's initial end-effector position p0.
- A virtual carriage / mass moves along the U-rail at a constant velocity, driving the robot along with it
  via compliant TanhSpring and LinearDamper coupling.
- At t = 5.0s, a strong external countering force is injected on the robot end-effector opposing the spring force,
  causing the robot to come to rest while the mass continues driving along the rail.
- At t = 9.0s (after 4 seconds), the countering force is released. The stretched spring accelerates the robot
  forward, and the robot catches up and resumes following the mass.
- Same ROS 2 toggles:
  1) --publish-state: Publishes robot states to ROS.
  2) --update-state: Updates MuJoCo robot state from ROS (/robot/joint_states).
  3) --publish-torques: Publishes computed VMC torques through ROS (/mujoco/robot/torques).
  * Safety: --publish-torques requires --update-state.
- Supports passive viewer or headless mode (--headless).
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
    ObjectState,
    RobotROSBridge,
    RobotStateSynchronizer,
    StaticObject,
    TanhSpring,
    TraversalOrder,
    VirtualConnection,
    VirtualMechanism,
    VirtualSlider,
    draw_capsule_line,
    draw_spring_damper,
    resolve_menagerie_path,
)


def load_fr3_model(menagerie_path: Path) -> mujoco.MjModel:
    """Loads Menagerie FR3 scene with native attachment_site as TCP."""
    scene_xml = menagerie_path / "franka_fr3" / "scene.xml"
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION
    return model


def draw_u_rail_and_mechanics(
    scene: mujoco.MjvScene,
    waypoints: list[np.ndarray],
    p_mass: np.ndarray,
    p_ee: np.ndarray,
    f_counter: np.ndarray | None = None,
) -> None:
    """Renders the U-shaped guide rail, the moving mass, the spring, and counter-force vector."""
    if scene.ngeom + 6 > scene.maxgeom:
        return

    # 1. Render U-Rail segments (capsules)
    for i in range(len(waypoints) - 1):
        p1, p2 = waypoints[i], waypoints[i + 1]
        disp = p2 - p1
        dist = float(np.linalg.norm(disp))
        if dist > 1e-4 and scene.ngeom < scene.maxgeom:
            midpoint = (p1 + p2) / 2.0
            z_axis = disp / dist
            ref = np.array([1.0, 0.0, 0.0]) if abs(z_axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            x_axis = np.cross(ref, z_axis)
            x_axis /= np.linalg.norm(x_axis)
            y_axis = np.cross(z_axis, x_axis)
            mat = np.column_stack([x_axis, y_axis, z_axis]).flatten()
            mujoco.mjv_initGeom(
                scene.geoms[scene.ngeom],
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                size=np.array([0.005, dist / 2.0, 0.0]),
                pos=midpoint,
                mat=mat,
                rgba=np.array([0.0, 0.85, 0.95, 0.4], dtype=np.float32),
            )
            scene.ngeom += 1

    # 2. Render Moving Mass (Gold Sphere) & Dynamic Spring Line to EE
    draw_spring_damper(scene, p_ee, p_mass, radius=0.004, anchor_radius=0.024, anchor_rgba=[1.0, 0.82, 0.1, 0.95])

    # 3. Render Countering Force Vector (Red Capsule)
    if f_counter is not None and np.linalg.norm(f_counter) > 1e-3 and scene.ngeom < scene.maxgeom:
        f_norm = float(np.linalg.norm(f_counter))
        scale = 0.004
        arrow_len = f_norm * scale
        z_c = f_counter / f_norm
        ref = np.array([1.0, 0.0, 0.0]) if abs(z_c[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        x_c = np.cross(ref, z_c)
        x_c /= np.linalg.norm(x_c)
        y_c = np.cross(z_c, x_c)
        mat_c = np.column_stack([x_c, y_c, z_c]).flatten()
        p_c_mid = p_ee + 0.5 * arrow_len * z_c

        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom],
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            size=np.array([0.007, arrow_len / 2.0, 0.0]),
            pos=p_c_mid,
            mat=mat_c,
            rgba=np.array([1.0, 0.05, 0.05, 0.9], dtype=np.float32),
        )
        scene.ngeom += 1


def main():
    parser = argparse.ArgumentParser(description="Franka FR3 U-Shaped Rail Follower with Counter-Force")
    parser.add_argument("--publish-state", action="store_true", help="1) Publish robot state to ROS")
    parser.add_argument("--update-state", action="store_true", help="2) Update MuJoCo robot state from ROS")
    parser.add_argument("--publish-torques", action="store_true", help="3) Publish computed VMC torques through ROS")
    parser.add_argument("--reliable", action="store_true", help="Use RELIABLE QoS instead of default BEST_EFFORT")
    parser.add_argument("--headless", action="store_true", help="Run in headless mode without viewer")
    parser.add_argument("--speed", type=float, default=0.08, help="Constant velocity of mass along rail in m/s (default: 0.08)")
    parser.add_argument("--hold-start", type=float, default=5.0, help="Time in seconds when counter-force is applied (default: 5.0)")
    parser.add_argument("--hold-duration", type=float, default=4.0, help="Duration in seconds robot is held at rest (default: 4.0)")
    parser.add_argument("--duration", type=float, default=0.0, help="Total simulation duration in seconds if headless")
    parser.add_argument("--sub-topic", "--topic", dest="sub_topic", type=str, default="/robot/joint_states", help="Topic to receive robot states (default: /robot/joint_states)")
    parser.add_argument("--pub-state-topic", type=str, default="/mujoco/robot/joint_states", help="Topic to publish robot states")
    parser.add_argument("--pub-torque-topic", type=str, default="/mujoco/robot/torques", help="Topic to publish torques")
    parser.add_argument("--pub-rate", type=float, default=100.0, help="Publish rate in Hz")
    parser.add_argument("--stiffness", type=float, default=800.0, help="VMC spring stiffness (N/m)")
    parser.add_argument("--damping", type=float, default=50.0, help="VMC damper coefficient (N*s/m)")
    parser.add_argument(
        "--timestep",
        type=float,
        default=0.001,
        help="Simulation physics timestep in seconds (default: 0.001 s, i.e. 1000 Hz matching Franka FCI)",
    )
    args = parser.parse_args()

    if args.publish_torques and not args.update_state:
        raise ValueError("Configuration error: --publish-torques requires --update-state to be enabled.")

    menagerie_path = resolve_menagerie_path()
    model = load_fr3_model(menagerie_path)
    model.opt.timestep = args.timestep
    data = mujoco.MjData(model)

    if model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    # Connect EE to attachment_site
    ee_site_id = model.site("attachment_site").id
    ee_body_id = model.site_bodyid[ee_site_id]
    robot_ee = MuJoCoSite(ee_site_id, "attachment_site")

    # 1. Starting position p0 from forward kinematics
    p0 = data.site_xpos[ee_site_id].copy()

    # 2. Build U-Shaped Waypoints in horizontal XY plane:
    # Segment 1: p0 -> p1 along +X (+0.25 m)
    # Segment 2: p1 -> p2 along +Y (+0.20 m)
    # Segment 3: p2 -> p3 along -X (-0.25 m)
    p1 = p0 + np.array([0.25, 0.0, 0.0])
    p2 = p1 + np.array([0.0, 0.20, 0.0])
    p3 = p2 + np.array([-0.25, 0.0, 0.0])
    u_waypoints = [p0, p1, p2, p3]

    # 3. Virtual Slider moving along the U-rail at constant velocity
    slider = VirtualSlider(
        u_waypoints,
        speed=args.speed,
        order=TraversalOrder.PING_PONG,
        arrival_threshold=0.015,
        lag_tolerance=10.0,  # Allows mass to drive ahead even if robot is halted
    )

    moving_mass = StaticObject(
        ObjectState(position=slider.pos, linear_velocity=slider.vel),
        name="moving_mass",
    )

    # 4. Compliant coupling between robot end-effector and moving mass
    connection = VirtualConnection(
        source=robot_ee,
        target=moving_mass,
        components=[
            TanhSpring(stiffness=args.stiffness, max_force=80.0),
            LinearDamper(damping=args.damping),
        ],
        name="ee_to_u_rail_mass",
    )
    mechanism = VirtualMechanism([connection])

    # 5. State Synchronizer and Bridge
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
        node_name="fr3_ros_u_rail_follower",
        reliable=args.reliable,
    )
    bridge.start()

    print("\n==================================================================")
    print(" Franka FR3 U-Shaped Rail Follower (Virtual Mechanism)")
    print(f" - Initial EE Pose: p0 = {np.round(p0, 3)}")
    print(f" - U-Rail Waypoints: 4 points defining U-curve in XY plane")
    print(f" - Mass Speed: {args.speed:.2f} m/s (constant velocity along rail)")
    print(f" - Counter-Force Window: t = {args.hold_start:.1f}s to {args.hold_start + args.hold_duration:.1f}s")
    print(f" - Mode: {'HEADLESS' if args.headless else 'PASSIVE VIEWER'}")
    print("==================================================================\n")

    dt = model.opt.timestep
    counter_announced = False
    release_announced = False
    cur_mass_pos = slider.pos
    cur_f_counter = None

    def step_iteration(t_elapsed: float):
        nonlocal counter_announced, release_announced

        # A. Update robot state from ROS if enabled
        if args.update_state:
            bridge.apply_incoming_state(data, forward=True)

        # B. Advance the virtual mass along the U-rail at constant velocity
        mass_pos, mass_vel = slider.step(dt)
        moving_mass.set_state(ObjectState(position=mass_pos, linear_velocity=mass_vel))

        # C. Compute VMC forces from the spring-damper
        data.qfrc_applied[:] = 0.0
        vmc_forces = mechanism.apply(model, data)
        f_spring_on_robot = vmc_forces.get(robot_ee, np.zeros(3))[:3]

        # D. Counter-Force Phase: counteract spring force to hold robot at rest
        active_f_counter = None
        if args.hold_start <= t_elapsed <= (args.hold_start + args.hold_duration):
            if not counter_announced:
                print(f"[COUNTER-FORCE] Countering force active at t={t_elapsed:.2f}s! Robot brought to rest while mass drives on.")
                counter_announced = True
            # Actively counter the spring force plus heavy viscous damping to hold stationary
            jacp = np.zeros((3, model.nv))
            jacr = np.zeros((3, model.nv))
            mujoco.mj_jacSite(model, data, jacp, jacr, ee_site_id)
            ee_vel = jacp @ data.qvel
            active_f_counter = -f_spring_on_robot - 80.0 * ee_vel

            mujoco.mj_applyFT(
                model,
                data,
                active_f_counter,
                np.zeros(3),
                data.site_xpos[ee_site_id],
                ee_body_id,
                data.qfrc_applied,
            )
        elif t_elapsed > (args.hold_start + args.hold_duration) and not release_announced:
            print(f"[COUNTER-FORCE] Countering force released at t={t_elapsed:.2f}s! Robot springs forward and catches up!")
            release_announced = True

        # E. Publish computed torques / state
        vmc_torques = np.array([data.qfrc_applied[adr] for adr in synchronizer.qvel_indices], dtype=float)
        if args.publish_state or args.publish_torques:
            bridge.publish_now(data, torques=vmc_torques if args.publish_torques else None)

        # F. Step native simulation with gravity compensation across all bodies
        data.qfrc_applied[:] += data.qfrc_bias[:]
        mujoco.mj_step(model, data)
        return mass_pos, active_f_counter

    if args.headless:
        t_start = time.perf_counter()
        sim_time = 0.0
        while args.duration <= 0 or sim_time < args.duration:
            if args.update_state:
                q, dq = bridge.wait_for_new_state(timeout=0.005)
                if q is not None:
                    synchronizer.set_state(data, q, dq, forward=True)
                    step_iteration(sim_time)
                    sim_time += dt
            else:
                wall_time = time.perf_counter() - t_start
                if wall_time - sim_time > 0.1:
                    sim_time = wall_time
                while sim_time < wall_time and (args.duration <= 0 or sim_time < args.duration):
                    step_iteration(sim_time)
                    sim_time += dt
                time.sleep(0.0002)
        print("[INFO] Headless U-rail run completed.")
    else:
        t_start = time.perf_counter()
        sim_time = 0.0
        with viewer.launch_passive(model, data) as v:
            while v.is_running() and (args.duration <= 0 or sim_time < args.duration):
                if args.update_state:
                    q, dq = bridge.wait_for_new_state(timeout=0.002)
                    if q is not None:
                        synchronizer.set_state(data, q, dq, forward=True)
                        cur_mass_pos, cur_f_counter = step_iteration(sim_time)
                        sim_time += dt
                else:
                    wall_time = time.perf_counter() - t_start
                    if wall_time - sim_time > 0.1:
                        sim_time = wall_time
                    while sim_time < wall_time:
                        cur_mass_pos, cur_f_counter = step_iteration(sim_time)
                        sim_time += dt

                with v.lock():
                    v.user_scn.ngeom = 0
                    draw_u_rail_and_mechanics(
                        v.user_scn,
                        waypoints=u_waypoints,
                        p_mass=cur_mass_pos,
                        p_ee=data.site_xpos[ee_site_id],
                        f_counter=cur_f_counter,
                    )
                v.sync()
                time.sleep(0.001)


if __name__ == "__main__":
    main()

