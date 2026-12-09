#!/usr/bin/env python3
"""Franka FR3 One-Way Force Demonstration along Local +Z Rigid Link Prismatic Guide.

Concept & Demonstration:
1. Builds on the dual-spring local +Z rigid link prismatic constraint.
2. An external pushing force is applied to the robot along the link's axis of motion (u_z).
3. Phase 1 (Bidirectional):
   Both robot and virtual link move in unison along the slide axis because spring-damper
   forces act bidirectionally on both the robot (source) and the virtual link (target).
4. Phase 2 (One-Way Transition at t = 5.0s):
   Forces applied ON THE VIRTUAL LINK are disabled:
     conn_base.apply_to_target = False
     conn_tip.apply_to_target = False
   - Because the virtual link no longer receives driving spring forces, joint damping brings
     the virtual link to a complete stop at its current position.
   - The robot continues to receive restoring forces from the springs (apply_to_source = True).
   - The springs pull and lock the robot to the stationary position of the link where it stopped.
5. Standard ROS 2 toggles:
   --publish-state, --update-state, --publish-torques (validation: torques requires update-state).
6. Runs with passive viewer by default, or headless via --headless.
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
    RobotROSBridge,
    RobotStateSynchronizer,
    TanhSpring,
    VirtualConnection,
    VirtualMechanism,
    draw_spring_damper,
    resolve_menagerie_path,
)


def build_dual_link_model(
    menagerie_path: Path,
    p_init: np.ndarray,
    u_z: np.ndarray,
    link_length: float = 0.20,
    damping: float = 8.0,
) -> tuple[mujoco.MjModel, str]:
    """Dynamically extends rigid link on robot EE and creates virtual prismatic link in MjSpec."""
    scene_xml = menagerie_path / "franka_fr3" / "scene.xml"
    spec = mujoco.MjSpec.from_file(str(scene_xml))

    ee_candidates = ["fr3_hand", "hand", "fr3_link7", "link7"]
    ee_spec = next(b for b in spec.bodies if b.name in ee_candidates)

    L = float(link_length)

    # 1. Extend rigid link from native attachment_site along robot local +z axis
    ee_spec.add_site(name="ee_link_tip", pos=[0.0, 0.0, 0.107 + L], size=[0.012, 0.0, 0.0], rgba=[1.0, 0.2, 0.2, 0.8])
    ee_spec.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.0, 0.107, 0.0, 0.0, 0.107 + L],
        size=[0.007, 0.0, 0.0],
        rgba=[0.1, 0.6, 1.0, 0.7],
        contype=0,
        conaffinity=0,
    )

    # 2. Virtual prismatic link sliding along u_z
    v_link = spec.worldbody.add_body(name="prismatic_link", pos=p_init)
    v_link.add_joint(
        name="z_slide_joint",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=u_z,
        damping=damping,
    )

    tip_offset = L * u_z
    v_link.add_site(name="v_link_base", pos=[0.0, 0.0, 0.0], size=[0.014, 0.0, 0.0], rgba=[0.0, 1.0, 0.3, 0.8])
    v_link.add_site(name="v_link_tip", pos=tip_offset, size=[0.014, 0.0, 0.0], rgba=[1.0, 0.2, 0.2, 0.8])

    v_link.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=np.concatenate([[0.0, 0.0, 0.0], tip_offset]),
        size=[0.009, 0.0, 0.0],
        rgba=[1.0, 0.82, 0.1, 0.8],
        mass=0.5,
        contype=0,
        conaffinity=0,
    )

    model = spec.compile()
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION
    return model, ee_spec.name


def draw_visuals(
    scene: mujoco.MjvScene,
    p_init: np.ndarray,
    u_z: np.ndarray,
    p_r_base: np.ndarray,
    p_r_tip: np.ndarray,
    p_v_base: np.ndarray,
    p_v_tip: np.ndarray,
    is_one_way: bool,
    f_push: np.ndarray | None = None,
) -> None:
    if scene.ngeom + 4 > scene.maxgeom:
        return

    # 1. Guide rail axis line
    rail_extent = 0.35
    p_axis_start = p_init - rail_extent * u_z
    p_axis_end = p_init + rail_extent * u_z
    disp_axis = p_axis_end - p_axis_start
    length_axis = float(np.linalg.norm(disp_axis))

    z_axis = disp_axis / length_axis
    ref = np.array([1.0, 0.0, 0.0]) if abs(z_axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(ref, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    mat_rail = np.column_stack([x_axis, y_axis, z_axis]).flatten()

    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        size=np.array([0.002, length_axis / 2.0, 0.0]),
        pos=(p_axis_start + p_axis_end) / 2.0,
        mat=mat_rail,
        rgba=np.array([1.0, 1.0, 1.0, 0.25], dtype=np.float32),
    )
    scene.ngeom += 1

    # 2. Base Spring-Damper Connection
    draw_spring_damper(scene, p_r_base, p_v_base, radius=0.004, anchor_rgba=[0.1, 0.9, 0.9, 0.8] if is_one_way else [0.0, 1.0, 0.3, 0.8])

    # 3. Tip Spring-Damper Connection
    draw_spring_damper(scene, p_r_tip, p_v_tip, radius=0.004, anchor_rgba=[0.1, 0.9, 0.9, 0.8] if is_one_way else [1.0, 0.2, 0.2, 0.8])


def main():
    parser = argparse.ArgumentParser(description="Franka FR3 One-Way Force Prismatic Link Demonstration")
    parser.add_argument("--publish-state", action="store_true", help="1) Publish robot state to ROS")
    parser.add_argument("--update-state", action="store_true", help="2) Update MuJoCo robot state from ROS")
    parser.add_argument("--publish-torques", action="store_true", help="3) Publish computed VMC torques through ROS")
    parser.add_argument("--reliable", action="store_true", help="Use RELIABLE QoS instead of default BEST_EFFORT")
    parser.add_argument("--headless", action="store_true", help="Run in headless mode without viewer")
    parser.add_argument("--switch-time", type=float, default=5.0, help="Time in seconds when forces on the link are disabled (default: 5.0)")
    parser.add_argument("--duration", type=float, default=0.0, help="Total simulation duration if headless (default: 20)")
    parser.add_argument("--link-length", type=float, default=0.20, help="Length of extended rigid link in meters")
    parser.add_argument("--push-force", type=float, default=18.0, help="Magnitude of external push along u_z in Newtons (default: 18)")
    parser.add_argument("--sub-topic", "--topic", dest="sub_topic", type=str, default="/robot/joint_states", help="Topic to receive robot states (default: /robot/joint_states)")
    parser.add_argument("--pub-state-topic", type=str, default="/mujoco/robot/joint_states", help="Topic to publish robot states")
    parser.add_argument("--pub-torque-topic", type=str, default="/mujoco/robot/torques", help="Topic to publish torques")
    parser.add_argument("--pub-rate", type=float, default=100.0, help="Publish rate in Hz")
    parser.add_argument("--stiffness", type=float, default=1000.0, help="VMC spring stiffness (N/m)")
    parser.add_argument("--damping", type=float, default=40.0, help="VMC damper coefficient (N*s/m)")
    parser.add_argument("--timestep", type=float, default=0.001, help="Simulation physics timestep in seconds (default: 0.001 s, i.e. 1000 Hz matching Franka FCI)")
    args = parser.parse_args()

    if args.publish_torques and not args.update_state:
        raise ValueError("Configuration error: --publish-torques requires --update-state to be enabled.")

    menagerie_path = resolve_menagerie_path()
    scene_xml = menagerie_path / "franka_fr3" / "scene.xml"
    base_model = mujoco.MjModel.from_xml_path(str(scene_xml))
    base_data = mujoco.MjData(base_model)
    if base_model.nkey > 0:
        mujoco.mj_resetDataKeyframe(base_model, base_data, 0)
    mujoco.mj_forward(base_model, base_data)

    # Initial position and local +z axis of attachment_site in world
    att_site_id = base_model.site("attachment_site").id
    p_init = base_data.site_xpos[att_site_id].copy()
    R_init = base_data.site_xmat[att_site_id].reshape(3, 3)
    u_z = R_init[:, 2].copy()
    u_z /= np.linalg.norm(u_z)

    # Build model with rigid link and virtual prismatic link
    model, ee_body_name = build_dual_link_model(
        menagerie_path=menagerie_path,
        p_init=p_init,
        u_z=u_z,
        link_length=args.link_length,
    )
    model.opt.timestep = args.timestep
    data = mujoco.MjData(model)
    if model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    ee_body_id = model.body(ee_body_name).id

    # Resolve connection sites (connect r_base to attachment_site)
    r_base_site = MuJoCoSite(model.site("attachment_site").id, "attachment_site")
    r_tip_site = MuJoCoSite(model.site("ee_link_tip").id, "robot_ee_tip")
    v_base_site = MuJoCoSite(model.site("v_link_base").id, "v_link_base")
    v_tip_site = MuJoCoSite(model.site("v_link_tip").id, "v_link_tip")

    conn_base = VirtualConnection(
        source=r_base_site,
        target=v_base_site,
        components=[
            TanhSpring(stiffness=args.stiffness, max_force=75.0),
            LinearDamper(damping=args.damping),
        ],
        name="link_base_spring",
    )
    conn_tip = VirtualConnection(
        source=r_tip_site,
        target=v_tip_site,
        components=[
            TanhSpring(stiffness=args.stiffness, max_force=75.0),
            LinearDamper(damping=args.damping),
        ],
        name="link_tip_spring",
    )
    mechanism = VirtualMechanism([conn_base, conn_tip])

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
        node_name="fr3_one_way_link_z",
        reliable=args.reliable,
    )
    bridge.start()

    print("\n==================================================================")
    print(" Franka FR3 One-Way Force Prismatic Link Demonstration")
    print(f" - Timestep: {model.opt.timestep:.4f} s ({1.0 / model.opt.timestep:.0f} Hz FCI pacing)")
    print(f" - Local +Z Link Axis: {np.round(u_z, 3)}")
    print(f" - External pushing force along u_z: {args.push_force} N")
    print(f" - Phase 1 (0.0s - {args.switch_time:.1f}s): Bidirectional forces (robot and link slide together)")
    print(f" - Phase 2 (t > {args.switch_time:.1f}s): One-Way forces: link force disabled (apply_to_target = False)")
    print("   -> Virtual link freezes in place; robot is pulled and locked to where the link stopped!")
    print(f" - Mode: {'HEADLESS' if args.headless else 'PASSIVE VIEWER'}")
    print("==================================================================\n")

    dt = model.opt.timestep
    one_way_activated = False
    current_push = np.zeros(3)

    def step_iteration(t_elapsed: float):
        nonlocal one_way_activated

        if args.update_state:
            bridge.apply_incoming_state(data, forward=True)

        # Trigger one-way transition at switch_time
        if t_elapsed >= args.switch_time and not one_way_activated:
            conn_base.apply_to_target = False
            conn_tip.apply_to_target = False
            one_way_activated = True
            print(f"\n>>> [ONE-WAY TRANSITION at t={t_elapsed:.2f}s]")
            print(">>> Disabled spring forces on the virtual link (apply_to_target = False)!")
            print(">>> The virtual link stops and locks in space.")
            print(">>> The robot continues receiving forces and locks onto the stationary link position!\n")

        data.qfrc_applied[:] = 0.0
        mechanism.apply(model, data)

        # Apply continuous external push along link motion axis u_z
        f_push = args.push_force * u_z
        mujoco.mj_applyFT(
            model,
            data,
            f_push,
            np.zeros(3),
            data.site_xpos[r_base_site.site_id],
            ee_body_id,
            data.qfrc_applied,
        )

        vmc_torques = np.array([data.qfrc_applied[adr] for adr in synchronizer.qvel_indices], dtype=float)
        if args.publish_state or args.publish_torques:
            bridge.publish_now(data, torques=vmc_torques if args.publish_torques else None)

        data.qfrc_applied[:] += data.qfrc_bias[:]
        mujoco.mj_step(model, data)
        return f_push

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
        print("[INFO] Headless one-way run completed.")
    else:
        t_start = time.perf_counter()
        sim_time = 0.0
        with viewer.launch_passive(model, data) as v:
            while v.is_running() and (args.duration <= 0 or sim_time < args.duration):
                if args.update_state:
                    q, dq = bridge.wait_for_new_state(timeout=0.002)
                    if q is not None:
                        synchronizer.set_state(data, q, dq, forward=True)
                        current_push = step_iteration(sim_time)
                        sim_time += dt
                else:
                    wall_time = time.perf_counter() - t_start
                    if wall_time - sim_time > 0.1:
                        sim_time = wall_time
                    while sim_time < wall_time:
                        current_push = step_iteration(sim_time)
                        sim_time += dt

                with v.lock():
                    v.user_scn.ngeom = 0
                    draw_visuals(
                        v.user_scn,
                        p_init=p_init,
                        u_z=u_z,
                        p_r_base=data.site_xpos[r_base_site.site_id],
                        p_r_tip=data.site_xpos[r_tip_site.site_id],
                        p_v_base=data.site_xpos[v_base_site.site_id],
                        p_v_tip=data.site_xpos[v_tip_site.site_id],
                        is_one_way=one_way_activated,
                        f_push=current_push,
                    )
                v.sync()
                time.sleep(0.001)


if __name__ == "__main__":
    main()

