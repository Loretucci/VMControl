#!/usr/bin/env python3
"""Franka FR3 Motion Restrained along Local +Z Link Axis with Dual Spring VMC.

Demonstrates:
1. Extending a rigid rod of length L along the robot tool flange's local +Z axis
   (attachment_site at [0, 0, 0.107]), establishing:
     - Robot Link Base (r_base at attachment_site)
     - Robot Link Tip  (r_tip at attachment_site + [0, 0, L])
2. Dynamically spawning a virtual parallel prismatic link in world space:
     - Virtual Link Base (v_base at starting EE pos)
     - Virtual Link Tip  (v_tip at starting EE pos + L * u_z)
     - Constrained to slide strictly along the unit axis u_z via a slide joint.
3. Attaching two independent VMC spring-damper connections:
     - Connection 1: between r_base and v_base
     - Connection 2: between r_tip and v_tip
4. Enabling both pure simulation mode (single command) and real-time hardware mode (via ROS 2
   with safe lockstep execution and depth=1 real-time QoS).
5. Dynamic 3D visualization of springs stretching and compressing in the passive viewer.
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

try:
    from std_msgs.msg import Float64MultiArray
except ImportError:
    Float64MultiArray = None


class JointCommandSubscriber:
    """Subscribes to external slide displacement commands on ROS 2."""

    def __init__(self, node, topic: str = "/vmc/joint_cmd"):
        self.topic = topic
        self.latest_command: np.ndarray | None = None
        self._lock = threading.Lock()
        if node is not None and Float64MultiArray is not None:
            self._sub = node.create_subscription(
                Float64MultiArray, self.topic, self._cmd_cb, 10
            )

    def _cmd_cb(self, msg):
        data = np.array(msg.data, dtype=float)
        with self._lock:
            self.latest_command = data.copy()

    def get_latest_command(self) -> np.ndarray | None:
        with self._lock:
            if self.latest_command is None:
                return None
            cmd = self.latest_command.copy()
            self.latest_command = None
            return cmd


from mujoco_vmc import (
    LinearDamper,
    MuJoCoSite,
    RobotROSBridge,
    RobotStateSynchronizer,
    TanhSpring,
    VirtualConnection,
    VirtualMechanism,
    draw_capsule_line,
    draw_sphere,
    draw_spring_damper,
    resolve_menagerie_path,
)


def build_dual_link_model(
    menagerie_path: Path,
    p_init: np.ndarray,
    u_z: np.ndarray,
    link_length: float = 0.20,
    damping: float = 5.0,
) -> tuple[mujoco.MjModel, str]:
    """Dynamically extends rigid link on robot EE and creates virtual prismatic link in MjSpec."""
    scene_xml = menagerie_path / "franka_fr3" / "scene.xml"
    spec = mujoco.MjSpec.from_file(str(scene_xml))

    # 1. Resolve robot end-effector link body in spec
    ee_candidates = ["fr3_hand", "hand", "fr3_link7", "link7"]
    ee_spec = next(b for b in spec.bodies if b.name in ee_candidates)

    L = float(link_length)

    # 2. Extend rigid link from native attachment_site (pos=[0, 0, 0.107]) along robot local +z axis:
    ee_spec.add_site(name="ee_link_tip", pos=[0.0, 0.0, 0.107 + L], size=[0.012, 0.0, 0.0], rgba=[1.0, 0.2, 0.2, 0.8])
    ee_spec.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.0, 0.107, 0.0, 0.0, 0.107 + L],
        size=[0.007, 0.0, 0.0],
        rgba=[0.1, 0.6, 1.0, 0.7],
        contype=0,
        conaffinity=0,
    )

    # 3. Create virtual prismatic link in worldbody starting at p_init, sliding along u_z
    v_link = spec.worldbody.add_body(name="prismatic_link", pos=p_init)
    v_link.add_joint(
        name="z_slide_joint",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=u_z,
        damping=damping,
    )

    # Tip offset vector in world frame of the virtual link
    tip_offset = L * u_z
    v_link.add_site(name="v_link_base", pos=[0.0, 0.0, 0.0], size=[0.014, 0.0, 0.0], rgba=[0.0, 1.0, 0.3, 0.8])
    v_link.add_site(name="v_link_tip", pos=tip_offset, size=[0.014, 0.0, 0.0], rgba=[1.0, 0.2, 0.2, 0.8])

    # Visual geom with mass for physics inertia
    v_link.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=np.concatenate([[0.0, 0.0, 0.0], tip_offset]),
        size=[0.009, 0.0, 0.0],
        rgba=[1.0, 0.82, 0.1, 0.8],
        mass=0.2,
        contype=0,
        conaffinity=0,
    )

    model = spec.compile()
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION
    return model, ee_spec.name


def draw_visual_link_mechanics(
    scene: mujoco.MjvScene,
    p_init: np.ndarray,
    u_z: np.ndarray,
    p_r_base: np.ndarray,
    p_r_tip: np.ndarray,
    p_v_base: np.ndarray,
    p_v_tip: np.ndarray,
):
    """Renders virtual guide rail, target markers, and dynamic color-coded spring connections."""
    # 1. Guide Rail Cylinder along u_z
    rail_len = 1.0
    p_start = p_init - (rail_len / 2.0) * u_z
    p_end = p_init + (rail_len / 2.0) * u_z
    draw_capsule_line(scene, p_start, p_end, radius=0.003, rgba=[0.8, 0.8, 0.8, 0.35])

    # 2. Base Spring-Damper Connection
    draw_spring_damper(scene, p_r_base, p_v_base, radius=0.004, draw_anchor=True, anchor_rgba=[0.0, 0.9, 0.3, 0.8])

    # 3. Tip Spring-Damper Connection
    draw_spring_damper(scene, p_r_tip, p_v_tip, radius=0.004, draw_anchor=True, anchor_rgba=[1.0, 0.2, 0.2, 0.8])


def main():
    parser = argparse.ArgumentParser(description="Franka FR3 Motion Restrained along Local +Z Link Axis")
    # Standard ROS 2 Toggles
    parser.add_argument("--update-state", action="store_true", help="Synchronize robot joint state from real robot over ROS 2")
    parser.add_argument("--publish-state", action="store_true", help="Publish MuJoCo robot state to ROS 2")
    parser.add_argument("--publish-torques", action="store_true", help="Publish computed VMC torques to ROS 2")
    parser.add_argument("--reliable", action="store_true", help="Use RELIABLE QoS instead of default BEST_EFFORT")
    parser.add_argument("--sub-topic", "--topic", dest="sub_topic", type=str, default="/robot/joint_states", help="Topic to receive real robot states")
    parser.add_argument("--joint-cmd-topic", type=str, default="/vmc/joint_cmd", help="Topic to receive prismatic displacement commands")
    parser.add_argument("--torque-pub-topic", type=str, default="/mujoco/robot/torques", help="Topic to publish computed joint torques")
    parser.add_argument("--state-pub-topic", type=str, default="/mujoco/robot/joint_states", help="Topic to publish simulated/synced robot states")
    parser.add_argument("--torque-mode", type=str, choices=["total", "vmc"], default="vmc", help="Torque mode: 'total' or 'vmc'")

    # Physical / Execution Parameters
    parser.add_argument("--link-length", type=float, default=0.20, help="Length of extended rigid link in meters (default: 0.20)")
    parser.add_argument("--stiffness", type=float, default=1200.0, help="VMC spring stiffness for each endpoint in N/m (default: 1200.0)")
    parser.add_argument("--damping", type=float, default=50.0, help="VMC damper coefficient for each endpoint in N*s/m (default: 50.0)")
    parser.add_argument("--max-force", type=float, default=30.0, help="Maximum saturating VMC force per spring in N (default: 30.0)")
    parser.add_argument("--timestep", type=float, default=0.001, help="Simulation physics timestep in seconds (default: 0.001 s = 1000 Hz)")
    parser.add_argument("--headless", action="store_true", help="Run in headless mode without passive viewer")
    parser.add_argument("--duration", type=float, default=0.0, help="Simulation duration in seconds if running headless (<= 0 runs indefinitely)")
    args = parser.parse_args()

    # Safety Validation: publishing torques requires receiving robot states
    if args.publish_torques and not args.update_state:
        raise ValueError("Configuration error: --publish-torques requires --update-state to be enabled.")

    menagerie_path = resolve_menagerie_path()
    scene_xml = menagerie_path / "franka_fr3" / "scene.xml"
    if not scene_xml.exists():
        raise FileNotFoundError(f"Scene XML not found at {scene_xml}. Check your Menagerie installation.")

    # 1. Base model to receive initial pose and evaluate kinematics
    base_model = mujoco.MjModel.from_xml_path(str(scene_xml))
    base_data = mujoco.MjData(base_model)
    base_sync = RobotStateSynchronizer(base_model)

    # 2. Start ROS 2 Bridge if any ROS feature is active
    bridge = None
    if args.update_state or args.publish_state or args.publish_torques:
        bridge = RobotROSBridge(
            synchronizer=base_sync,
            sub_topic=args.sub_topic if args.update_state else None,
            pub_state_topic=args.state_pub_topic if args.publish_state else None,
            pub_torque_topic=args.torque_pub_topic if args.publish_torques else None,
            pub_rate_hz=0.0,  # 0.0 for direct zero-delay publish_now in 1 kHz lockstep
            node_name="fr3_prismatic_link_z",
            reliable=args.reliable,
        )
        bridge.start()

    joint_cmd_sub = (
        JointCommandSubscriber(bridge.node, topic=args.joint_cmd_topic)
        if bridge is not None and bridge.node is not None and args.joint_cmd_topic
        else None
    )

    # 3. Resolve initial robot pose: from real robot if --update-state, else default home keyframe
    initial_qpos = None
    if args.update_state and bridge is not None:
        print(f"[SETUP] Hardware mode: waiting for robot joint telemetry on {args.sub_topic}...")
        initial_qpos, _ = bridge.wait_for_new_state(timeout=1.0)
        if initial_qpos is not None:
            print(f"[ROS2] Received initial real robot joint state: {np.round(initial_qpos, 3)}")

    if initial_qpos is None:
        if base_model.nkey > 0:
            initial_qpos = base_model.key_qpos[0][:7].copy()
        else:
            initial_qpos = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
        print(f"[SETUP] Simulation mode: initialized to home joint pose: {np.round(initial_qpos, 3)}")

    # Evaluate initial robot end-effector position and orientation from attachment_site
    base_sync.set_state(base_data, initial_qpos, forward=True)
    att_site_id = base_model.site("attachment_site").id
    p_init = base_data.site_xpos[att_site_id].copy()
    R_init = base_data.site_xmat[att_site_id].reshape(3, 3).copy()
    u_z = R_init[:, 2].copy()
    u_z /= np.linalg.norm(u_z)

    print(f"[SETUP] Starting EE Position (attachment_site): {np.round(p_init, 3)} m")
    print(f"[SETUP] Starting Local +Z Axis in World: {np.round(u_z, 3)}")
    print(f"[SETUP] Extending rigid link of length {args.link_length:.2f} m along local +Z axis...")

    # 4. Dynamically build the MuJoCo model inside run code with the rigid links & prismatic joint
    model, ee_body_name = build_dual_link_model(
        menagerie_path=menagerie_path,
        p_init=p_init,
        u_z=u_z,
        link_length=args.link_length,
    )
    model.opt.timestep = args.timestep
    data = mujoco.MjData(model)

    sync = RobotStateSynchronizer(model)
    sync.set_state(data, initial_qpos, forward=True)
    if bridge is not None:
        bridge.synchronizer = sync

    # 5. Dual Spring-Damper Connections between Robot Link and Virtual Prismatic Link
    r_base_site = MuJoCoSite(model.site("attachment_site").id, "attachment_site")
    r_tip_site = MuJoCoSite(model.site("ee_link_tip").id, "robot_ee_tip")
    v_base_site = MuJoCoSite(model.site("v_link_base").id, "v_link_base")
    v_tip_site = MuJoCoSite(model.site("v_link_tip").id, "v_link_tip")

    conn_base = VirtualConnection(
        source=r_base_site,
        target=v_base_site,
        components=[
            TanhSpring(stiffness=args.stiffness, max_force=args.max_force),
            LinearDamper(damping=args.damping),
        ],
        name="link_base_spring",
    )
    conn_tip = VirtualConnection(
        source=r_tip_site,
        target=v_tip_site,
        components=[
            TanhSpring(stiffness=args.stiffness, max_force=args.max_force),
            LinearDamper(damping=args.damping),
        ],
        name="link_tip_spring",
    )
    mechanism = VirtualMechanism([conn_base, conn_tip])

    slide_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "z_slide_joint")
    slide_dof_adr = model.jnt_dofadr[slide_jnt_id]

    print("\n==================================================================")
    print(" Franka FR3 Prismatic Link Motion (Local +Z Axis Only)")
    print(f" - Hardware Mode: {'ENABLED (1 kHz Lockstep)' if args.update_state else 'DISABLED (Pure Simulation)'}")
    print(f" - QoS Reliability: {'RELIABLE' if args.reliable else 'BEST_EFFORT'} (depth=1)")
    print(f" - Mode: {'HEADLESS' if args.headless else 'PASSIVE VIEWER'}")
    print("==================================================================\n")

    dt = model.opt.timestep

    def step_iteration():
        # A. Check for external joint commands from ROS
        if joint_cmd_sub is not None:
            cmd = joint_cmd_sub.get_latest_command()
            if cmd is not None and len(cmd) > 0:
                print(f"[ROS2] Commanded displacement along link axis: q_z = {float(cmd[0]):+.3f} m")

        # B. Receive real-robot joint state if hardware mode
        if args.update_state and bridge is not None:
            new_q, new_dq = bridge.get_latest_state()
            if new_q is not None:
                sync.set_state(data, new_q, new_dq, forward=True)

        # C. Servo virtual prismatic link damping
        kd_joint = 20.0
        tau_joint = -kd_joint * data.qvel[slide_dof_adr]

        # D. Evaluate Virtual Mechanism
        data.qfrc_applied[:] = 0.0
        mechanism.apply(model, data)

        # E. Compute and publish torques immediately
        if args.publish_torques or args.publish_state:
            vmc_torques = np.array([data.qfrc_applied[adr] for adr in sync.qvel_indices], dtype=float)
            if args.torque_mode == "total":
                bias_torques = np.array([data.qfrc_bias[adr] for adr in sync.qvel_indices], dtype=float)
                required_torques = vmc_torques + bias_torques
            else:
                required_torques = vmc_torques

            if bridge is not None:
                bridge.publish_now(data, torques=required_torques if args.publish_torques else None)

        # F. Step physical simulation
        data.qfrc_applied[:] += data.qfrc_bias[:]
        data.qfrc_applied[slide_dof_adr] += tau_joint
        mujoco.mj_step(model, data)

    # 6. Execution Loop
    if args.headless:
        t_start = time.perf_counter()
        sim_time = 0.0
        try:
            while args.duration <= 0 or sim_time < args.duration:
                if args.update_state and bridge is not None:
                    q, dq = bridge.wait_for_new_state(timeout=0.005)
                    if q is not None:
                        sync.set_state(data, q, dq, forward=True)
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
        except KeyboardInterrupt:
            print("\n[INFO] Headless simulation interrupted by user.")
    else:
        t_start = time.perf_counter()
        sim_time = 0.0
        with viewer.launch_passive(model, data) as v:
            print("[INFO] Passive viewer active. Double-right-click and drag the robot end-effector!")
            while v.is_running() and (args.duration <= 0 or sim_time < args.duration):
                if args.update_state and bridge is not None:
                    q, dq = bridge.wait_for_new_state(timeout=0.002)
                    if q is not None:
                        sync.set_state(data, q, dq, forward=True)
                        step_iteration()
                        sim_time += dt
                else:
                    wall_time = time.perf_counter() - t_start
                    if wall_time - sim_time > 0.1:
                        sim_time = wall_time
                    while sim_time < wall_time:
                        step_iteration()
                        sim_time += dt

                # Visualize springs and rail
                with v.lock():
                    v.user_scn.ngeom = 0
                    draw_visual_link_mechanics(
                        v.user_scn,
                        p_init=p_init,
                        u_z=u_z,
                        p_r_base=data.site_xpos[r_base_site.site_id],
                        p_r_tip=data.site_xpos[r_tip_site.site_id],
                        p_v_base=data.site_xpos[v_base_site.site_id],
                        p_v_tip=data.site_xpos[v_tip_site.site_id],
                    )
                v.sync()
                time.sleep(0.001)

    if bridge is not None:
        bridge.stop()
    print("[INFO] Execution completed cleanly.")


if __name__ == "__main__":
    main()
