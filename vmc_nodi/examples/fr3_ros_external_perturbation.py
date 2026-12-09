#!/usr/bin/env python3
"""Franka FR3 ROS 2 Virtual Mechanism with External Perturbation at t=5s.

Features:
- Same structure as fr3_ros_dynamic_targets.py (ROS toggles, dynamic target subscriptions, headless option).
- External Perturbation:
  * At t = 5.0 seconds after start, a physical external disturbance force is injected into the robot end-effector.
  * The robot compliantly yields and deflects against the translational and rotational springs.
  * After the perturbation ends (default duration: 4.0s), the external force is released, and the robot
    springs back to track its target.
- Renders an orange disturbance force vector in the passive viewer during active perturbation.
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


def draw_visuals(
    scene: mujoco.MjvScene,
    p_ee: np.ndarray,
    p_ee_target: np.ndarray,
    p_elbow: np.ndarray,
    p_elbow_target: np.ndarray,
    f_ext: np.ndarray | None = None,
) -> None:
    """Draws target spheres, dynamic color-coded spring connections, and disturbance vector."""
    draw_spring_damper(scene, p_ee, p_ee_target, radius=0.004, anchor_rgba=[0.1, 0.9, 0.2, 0.8])
    draw_spring_damper(scene, p_elbow, p_elbow_target, radius=0.0035, anchor_rgba=[0.2, 0.6, 1.0, 0.8])

    # Disturbance Force Vector (Orange capsule pointing in force direction)
    if f_ext is not None and np.linalg.norm(f_ext) > 1e-3 and scene.ngeom < scene.maxgeom:
        f_norm = float(np.linalg.norm(f_ext))
        scale = 0.006  # 6 mm per Newton
        arrow_len = f_norm * scale
        z_axis = f_ext / f_norm
        ref = np.array([1.0, 0.0, 0.0]) if abs(z_axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        x_axis = np.cross(ref, z_axis)
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        mat = np.column_stack([x_axis, y_axis, z_axis]).flatten()
        p_arrow_mid = p_ee + 0.5 * arrow_len * z_axis

        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom],
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            size=np.array([0.007, arrow_len / 2.0, 0.0]),
            pos=p_arrow_mid,
            mat=mat,
            rgba=np.array([1.0, 0.5, 0.0, 0.9], dtype=np.float32),
        )
        scene.ngeom += 1


def main():
    parser = argparse.ArgumentParser(description="Franka FR3 ROS 2 Virtual Mechanism with External Perturbation")
    parser.add_argument("--publish-state", action="store_true", help="1) Publish robot state to ROS")
    parser.add_argument("--update-state", action="store_true", help="2) Update MuJoCo robot state from ROS")
    parser.add_argument("--publish-torques", action="store_true", help="3) Publish computed VMC torques through ROS")
    parser.add_argument("--reliable", action="store_true", help="Use RELIABLE QoS instead of default BEST_EFFORT")
    parser.add_argument("--headless", action="store_true", help="Run in headless mode without viewer")
    parser.add_argument("--duration", type=float, default=0.0, help="Max duration in seconds if headless")
    parser.add_argument("--perturb-start", type=float, default=5.0, help="Simulation time in seconds when perturbation begins")
    parser.add_argument("--perturb-duration", type=float, default=4.0, help="Duration of perturbation in seconds (default: 4.0)")
    parser.add_argument("--sub-topic", "--topic", dest="sub_topic", type=str, default="/robot/joint_states", help="Topic to receive robot states (default: /robot/joint_states)")
    parser.add_argument("--pub-state-topic", type=str, default="/mujoco/robot/joint_states", help="Topic to publish robot states")
    parser.add_argument("--pub-torque-topic", type=str, default="/mujoco/robot/torques", help="Topic to publish torques")
    parser.add_argument("--ee-target-topic", type=str, default="/vmc/target_ee_pose", help="Topic to update EE target pose")
    parser.add_argument("--elbow-target-topic", type=str, default="/vmc/target_elbow_pos", help="Topic to update elbow target position")
    parser.add_argument("--pub-rate", type=float, default=100.0, help="Publish rate in Hz")
    parser.add_argument(
        "--timestep",
        type=float,
        default=0.001,
        help="Simulation physics timestep in seconds (default: 0.001 s, i.e. 1000 Hz matching Franka FCI)",
    )
    args = parser.parse_args()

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
        node_name="fr3_ros_perturbation",
        reliable=args.reliable,
    )
    bridge.start()

    # Connect EE to attachment_site
    ee_site_id = model.site("attachment_site").id
    ee_body_id = model.site_bodyid[ee_site_id]
    robot_ee = MuJoCoSite(ee_site_id, "attachment_site")
    elbow_id = next(
        model.body(name).id
        for name in ["fr3_link4", "link4"]
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) != -1
    )
    robot_elbow = MuJoCoBody(elbow_id, "robot_elbow")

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

    ee_connection = VirtualConnection(
        source=robot_ee,
        target=target_ee,
        components=[
            LinearSpring(stiffness=600.0),
            LinearDamper(damping=45.0),
            RotationalSpring(stiffness=40.0),
            RotationalDamper(damping=4.0),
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

    # External disturbance force vector: 25 N in X, -15 N in Y
    f_disturbance = np.array([25.0, -15.0, 0.0])

    print("\n==================================================================")
    print(" Franka FR3 ROS 2 External Perturbation Example")
    print(f" - Disturbance force: {f_disturbance} N")
    print(f" - Perturbation triggers at t = {args.perturb_start:.1f}s for {args.perturb_duration:.1f}s")
    print(f" - Mode: {'HEADLESS' if args.headless else 'PASSIVE VIEWER'}")
    print("==================================================================\n")

    dt = model.opt.timestep
    perturb_announced = False
    released_announced = False
    current_f_ext = None

    def step_iteration(t_elapsed: float):
        nonlocal perturb_announced, released_announced

        if args.update_state:
            bridge.apply_incoming_state(data, forward=True)

        data.qfrc_applied[:] = 0.0
        mechanism.apply(model, data)

        # Check perturbation window: [t_start, t_start + duration]
        active_f_ext = None
        if args.perturb_start <= t_elapsed <= (args.perturb_start + args.perturb_duration):
            if not perturb_announced:
                print(f"[PERTURBATION] External force {f_disturbance} N applied to End-Effector at t={t_elapsed:.2f}s!")
                perturb_announced = True
            active_f_ext = f_disturbance.copy()
            # Apply external force directly to EE body at tcp site
            mujoco.mj_applyFT(
                model,
                data,
                active_f_ext,
                np.zeros(3),
                data.site_xpos[ee_site_id],
                ee_body_id,
                data.qfrc_applied,
            )
        elif t_elapsed > (args.perturb_start + args.perturb_duration) and not released_announced:
            print(f"[PERTURBATION] External force released at t={t_elapsed:.2f}s. Robot returning to target!")
            released_announced = True

        vmc_torques = np.array([data.qfrc_applied[adr] for adr in synchronizer.qvel_indices], dtype=float)

        if args.publish_state or args.publish_torques:
            bridge.publish_now(data, torques=vmc_torques if args.publish_torques else None)

        data.qfrc_applied[:] += data.qfrc_bias[:]
        mujoco.mj_step(model, data)
        return active_f_ext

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
                        current_f_ext = step_iteration(sim_time)
                        sim_time += dt
                else:
                    wall_time = time.perf_counter() - t_start
                    if wall_time - sim_time > 0.1:
                        sim_time = wall_time
                    while sim_time < wall_time:
                        current_f_ext = step_iteration(sim_time)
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
                        f_ext=current_f_ext,
                    )
                v.sync()
                time.sleep(0.001)


if __name__ == "__main__":
    main()

