import argparse
import time
import mujoco
from mujoco import viewer
import numpy as np

from mujoco_vmc import (
    LinearDamper,
    LinearSpring,
    MuJoCoBody,
    MuJoCoMocap,
    MuJoCoSite,
    TanhSpring,
    VirtualConnection,
    VirtualMechanism,
    load_env,
    render_mechanism_springs,
)


def main():
    parser = argparse.ArgumentParser(description="Franka FR3 Mocap Target Tracking Example")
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

    # Load Menagerie FR3 scene with mocap target bodies (resolves custom_envs & menagerie automatically)
    model = load_env("scene_mocap.xml")
    model.opt.timestep = args.timestep
    data = mujoco.MjData(model)

    # 1. Resolve attachment site for End-Effector and body for Elbow
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    if site_id == -1:
        raise ValueError("Site 'attachment_site' not found in model hierarchy.")

    candidate_elbow_names = ["fr3_link4", "link4"]
    elbow_id = next(
        (
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in candidate_elbow_names
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) != -1
        ),
        -1,
    )

    if elbow_id == -1:
        raise ValueError(
            f"Elbow body not found in model hierarchy. Looked for in {candidate_elbow_names}."
        )

    # 2. Resolve mocap body IDs for target markers (allows interactive mouse dragging in viewer)
    ee_mocap_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_ee")
    elbow_mocap_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_elbow")

    if ee_mocap_body_id == -1 or elbow_mocap_body_id == -1:
        raise ValueError("Mocap target bodies 'target_ee' or 'target_elbow' not found in model.")

    ee_mocap_id = model.body_mocapid[ee_mocap_body_id]
    elbow_mocap_id = model.body_mocapid[elbow_mocap_body_id]

    # 3. Define state providers and configure virtual components
    ee = MuJoCoSite(site_id, "attachment_site")
    elbow = MuJoCoBody(elbow_id, "elbow")
    target_ee = MuJoCoMocap(ee_mocap_id, "target_ee")
    target_elbow = MuJoCoMocap(elbow_mocap_id, "target_elbow")

    # End-Effector: Saturating spring (F_max = 60 N) + linear damper
    ee_spring = TanhSpring(stiffness=500.0, max_force=60.0)
    ee_damper = LinearDamper(damping=35.0)

    # Elbow: Softer linear spring + linear damper (guides elbow posture in nullspace)
    elbow_spring = LinearSpring(stiffness=150.0)
    elbow_damper = LinearDamper(damping=15.0)

    mechanism = VirtualMechanism([
        VirtualConnection(ee, target_ee, [ee_spring, ee_damper], name="ee_tracking"),
        VirtualConnection(elbow, target_elbow, [elbow_spring, elbow_damper], name="elbow_tracking"),
    ])

    # Simulation loop
    dt = model.opt.timestep

    # Reset to home configuration if keyframe exists
    if model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)

    def step_iteration():
        # Parameters and connection.enabled can be changed here every tick.
        data.qfrc_applied[:] = 0.0
        mechanism.apply(model, data)
        data.qfrc_applied[:] += data.qfrc_bias[:]

        # Forward physics integration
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

                # Sync viewer at 60 Hz with dynamic spring-damper visualization
                if wall_time - last_render >= render_interval:
                    if v.user_scn is not None:
                        with v.lock():
                            v.user_scn.ngeom = 0
                            render_mechanism_springs(v.user_scn, mechanism, model, data, radius=0.004)
                    v.sync()
                    last_render = wall_time
                else:
                    time.sleep(0.0002)


if __name__ == "__main__":
    main()