#!/usr/bin/env python3
"""Franka FR3 Simulation: Virtual Mechanism Coupling to Massless Points with 3D Rotational Spring.

Features:
- Pure MuJoCo simulation (no ROS required).
- End-Effector (TCP) coupled to a massless target frame in space via:
  * Translational compliance: LinearSpring + LinearDamper
  * Rotational compliance: RotationalSpring + RotationalDamper (based on SO(3) logarithmic map)
- Elbow coupled to a massless target point in space for nullspace posture guidance.
- Uses VirtualMechanism and VirtualConnection abstractions.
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
    parser = argparse.ArgumentParser(description="Franka FR3 Virtual Mechanism to Massless Points with Rotational Spring")
    parser.add_argument("--headless", action="store_true", help="Run in headless mode without passive viewer")
    parser.add_argument("--stiffness-pos", type=float, default=600.0, help="EE position spring stiffness (N/m)")
    parser.add_argument("--damping-pos", type=float, default=45.0, help="EE linear damper (N*s/m)")
    parser.add_argument("--stiffness-rot", type=float, default=40.0, help="EE rotational spring stiffness (N*m/rad)")
    parser.add_argument("--damping-rot", type=float, default=4.0, help="EE rotational damper (N*m*s/rad)")
    parser.add_argument("--elbow-stiffness", type=float, default=150.0, help="Elbow spring stiffness (N/m)")
    parser.add_argument("--elbow-damping", type=float, default=15.0, help="Elbow damper (N*s/m)")
    parser.add_argument("--duration", type=float, default=0.0, help="Duration in seconds if running headless (default: 20)")
    parser.add_argument(
        "--timestep",
        type=float,
        default=0.001,
        help="Simulation physics timestep in seconds (default: 0.001 s, i.e. 1000 Hz matching Franka FCI)",
    )
    args = parser.parse_args()

    menagerie_path = resolve_menagerie_path()
    model = load_fr3_model(menagerie_path)
    model.opt.timestep = args.timestep
    data = mujoco.MjData(model)

    if model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    # 1. Resolve body and site handles (connect EE to attachment_site)
    ee_site_id = model.site("attachment_site").id
    robot_ee = MuJoCoSite(ee_site_id, "attachment_site")

    elbow_candidates = ["fr3_link4", "link4"]
    elbow_id = next(
        model.body(name).id
        for name in elbow_candidates
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) != -1
    )
    robot_elbow = MuJoCoBody(elbow_id, "robot_elbow")

    # 2. Define massless target points in space
    # Target EE: position [0.45, 0.0, 0.40] with a 45-degree roll around X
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

    # Target Elbow: guidance position in nullspace
    elbow_target_pos = np.array([0.15, 0.25, 0.50])
    target_elbow = StaticObject(
        ObjectState(position=elbow_target_pos),
        name="target_elbow_massless",
    )

    # 3. Create Virtual Mechanism Connections
    # End-Effector: Translational spring-damper + Rotational spring-damper
    ee_connection = VirtualConnection(
        source=robot_ee,
        target=target_ee,
        components=[
            LinearSpring(stiffness=args.stiffness_pos),
            LinearDamper(damping=args.damping_pos),
            RotationalSpring(stiffness=args.stiffness_rot),
            RotationalDamper(damping=args.damping_rot),
        ],
        name="ee_to_target",
    )

    # Elbow: Soft translational spring-damper for postural nullspace control
    elbow_connection = VirtualConnection(
        source=robot_elbow,
        target=target_elbow,
        components=[
            LinearSpring(stiffness=args.elbow_stiffness),
            LinearDamper(damping=args.elbow_damping),
        ],
        name="elbow_to_target",
    )

    mechanism = VirtualMechanism([ee_connection, elbow_connection])

    print("\n==================================================================")
    print(" Franka FR3 Virtual Mechanism Simulation (Massless Targets)")
    print(" - EE Target: pos=[0.45, 0.0, 0.40], rot=45 deg Roll")
    print(f" - EE Compliance: K_pos={args.stiffness_pos} N/m, K_rot={args.stiffness_rot} N*m/rad")
    print(f" - Elbow Compliance: K_elbow={args.elbow_stiffness} N/m")
    print(f" - Mode: {'HEADLESS' if args.headless else 'PASSIVE VIEWER'}")
    print("==================================================================\n")

    def step_simulation():
        data.qfrc_applied[:] = 0.0
        mechanism.apply(model, data)
        data.qfrc_applied[:] += data.qfrc_bias
        mujoco.mj_step(model, data)

    dt = model.opt.timestep

    if args.headless:
        t_start = time.perf_counter()
        sim_time = 0.0
        while sim_time < args.duration:
            wall_time = time.perf_counter() - t_start
            if wall_time - sim_time > 0.1:
                sim_time = wall_time

            while sim_time < wall_time and sim_time < args.duration:
                step_simulation()
                sim_time += dt

            time.sleep(0.0002)
        print("[INFO] Headless simulation completed successfully.")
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
                    step_simulation()
                    sim_time += dt

                if wall_time - last_render >= render_interval:
                    if v.user_scn is not None:
                        with v.lock():
                            v.user_scn.ngeom = 0
                            draw_visuals(
                                v.user_scn,
                                p_ee=data.site_xpos[ee_site_id],
                                p_ee_target=ee_target_pos,
                                p_elbow=data.xpos[elbow_id],
                                p_elbow_target=elbow_target_pos,
                            )
                    v.sync()
                    last_render = wall_time
                else:
                    time.sleep(0.0002)


if __name__ == "__main__":
    main()

