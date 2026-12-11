#!/usr/bin/env python3
"""Franka FR3 Compliant Motion Restrained to a 2D Horizontal XY-Plane via Virtual Prismatic Slider.

Demonstrates:
1. Creating a virtual 2D planar prismatic slider in worldbody constrained strictly to the horizontal XY plane.
2. Coupling the Franka FR3 end-effector (attachment_site) to the planar carriage via
   a compliant VMC TanhSpring and LinearDamper.
3. Enabling both pure simulation mode (single command) and real-time hardware mode (via ROS 2
   with safe lockstep execution and depth=1 real-time QoS).
4. Dynamic 3D visualization of the planar guide frame and color-coded spring stretching in the viewer.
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
    """Subscribes to external 2D planar displacement commands on ROS 2."""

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
    MuJoCoBody,
    MuJoCoSite,
    RobotROSBridge,
    RobotStateSynchronizer,
    TanhSpring,
    VirtualConnection,
    VirtualMechanism,
    draw_capsule_line,
    draw_spring_damper,
    resolve_menagerie_path,
)


def build_prismatic_2d_model(menagerie_path: Path, p_init: np.ndarray, damping: float = 8.0) -> mujoco.MjModel:
    """Dynamically creates a 2D planar slide joint structure in worldbody."""
    scene_xml = menagerie_path / "franka_fr3" / "scene.xml"
    spec = mujoco.MjSpec.from_file(str(scene_xml))

    # Intermediate body for X slide
    mid_body = spec.worldbody.add_body(name="prismatic_x_intermediate", pos=p_init)
    mid_body.add_joint(
        name="slide_x_joint",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[1.0, 0.0, 0.0],
        damping=damping,
    )

    # Final slider body for Y slide
    slider = mid_body.add_body(name="prismatic_xy_slider", pos=[0.0, 0.0, 0.0])
    slider.add_joint(
        name="slide_y_joint",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[0.0, 1.0, 0.0],
        damping=damping,
    )

    slider.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.035, 0.010, 0.0],
        rgba=[0.1, 0.85, 0.95, 0.8],
        mass=0.5,
        contype=0,
        conaffinity=0,
    )
    slider.add_site(
        name="slider_site",
        pos=[0.0, 0.0, 0.0],
        size=[0.012, 0.0, 0.0],
        rgba=[1.0, 0.6, 0.0, 0.8],
    )

    model = spec.compile()
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION
    return model


def draw_visual_plane_and_spring(scene: mujoco.MjvScene, p_init: np.ndarray, p_slider: np.ndarray, p_ee: np.ndarray):
    """Renders virtual XY cross-grid and dynamic color-coded spring connection."""
    extent = 0.45
    # X cross rail
    draw_capsule_line(scene, p_init + [-extent, 0, 0], p_init + [extent, 0, 0], radius=0.003, rgba=[0.0, 0.85, 0.95, 0.35])
    # Y cross rail
    draw_capsule_line(scene, p_init + [0, -extent, 0], p_init + [0, extent, 0], radius=0.003, rgba=[0.0, 0.85, 0.95, 0.35])

    # Dynamic spring line between EE and virtual planar carriage
    draw_spring_damper(scene, p_ee, p_slider, radius=0.004, draw_anchor=True, anchor_rgba=[1.0, 0.6, 0.0, 0.8])


def main():
    parser = argparse.ArgumentParser(description="Franka FR3 2D Prismatic Planar Motion in XY-Plane")
    # Standard ROS 2 Toggles
    parser.add_argument("--update-state", action="store_true", help="Synchronize robot joint state from real robot over ROS 2")
    parser.add_argument("--publish-state", action="store_true", help="Publish MuJoCo robot state to ROS 2")
    parser.add_argument("--publish-torques", action="store_true", help="Publish computed VMC torques to ROS 2")
    parser.add_argument("--reliable", action="store_true", help="Use RELIABLE QoS instead of default BEST_EFFORT")
    parser.add_argument("--sub-topic", "--topic", dest="sub_topic", type=str, default="/robot/joint_states", help="Topic to receive real robot states")
    parser.add_argument("--joint-cmd-topic", type=str, default="/vmc/joint_cmd", help="Topic to receive joint position commands")
    parser.add_argument("--torque-pub-topic", type=str, default="/mujoco/robot/torques", help="Topic to publish computed joint torques")
    parser.add_argument("--state-pub-topic", type=str, default="/mujoco/robot/joint_states", help="Topic to publish simulated/synced robot states")
    parser.add_argument("--torque-mode", type=str, choices=["total", "vmc"], default="vmc", help="Torque mode: 'total' or 'vmc'")

    # Physical / Execution Parameters
    parser.add_argument("--stiffness", type=float, default=1200.0, help="VMC spring stiffness (N/m)")
    parser.add_argument("--damping", type=float, default=50.0, help="VMC damper coefficient (N*s/m)")
    parser.add_argument("--max-force", type=float, default=30.0, help="Maximum saturating VMC force (N)")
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
            pub_rate_hz=0.0,  # 0.0 indicates direct zero-delay publish_now in 1 kHz lockstep
            node_name="fr3_prismatic_2d_xy",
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

    # Evaluate initial robot end-effector position from attachment_site
    base_sync.set_state(base_data, initial_qpos, forward=True)
    att_site_id_base = base_model.site("attachment_site").id
    p_init = base_data.site_xpos[att_site_id_base].copy()

    # 4. Dynamically build the MuJoCo model with the 2D planar prismatic joints
    model = build_prismatic_2d_model(menagerie_path, p_init)
    model.opt.timestep = args.timestep
    data = mujoco.MjData(model)

    sync = RobotStateSynchronizer(model)
    sync.set_state(data, initial_qpos, forward=True)
    if bridge is not None:
        bridge.synchronizer = sync

    att_site_id = model.site("attachment_site").id
    slider_id = model.body("prismatic_xy_slider").id
    j_x_id = model.joint("slide_x_joint").id
    j_y_id = model.joint("slide_y_joint").id
    dof_x = model.jnt_dofadr[j_x_id]
    dof_y = model.jnt_dofadr[j_y_id]

    # 5. Virtual Model Control Coupling (Robot EE site <-> 2D Planar Slider)
    robot_ee = MuJoCoSite(att_site_id, "attachment_site")
    prismatic_slider = MuJoCoBody(slider_id, "prismatic_xy_slider")
    connection = VirtualConnection(
        source=robot_ee,
        target=prismatic_slider,
        components=[
            TanhSpring(stiffness=args.stiffness, max_force=args.max_force),
            LinearDamper(damping=args.damping),
        ],
        name="ee_to_planar_slider",
    )
    mechanism = VirtualMechanism([connection])

    print("\n==================================================================")
    print(f" Franka FR3 2D Prismatic Planar Motion (XY Plane Only)")
    print(f" - Fixed Height (z): {p_init[2]:.3f} m")
    print(f" - Hardware Mode: {'ENABLED (1 kHz Lockstep)' if args.update_state else 'DISABLED (Pure Simulation)'}")
    print(f" - QoS Reliability: {'RELIABLE' if args.reliable else 'BEST_EFFORT'} (depth=1)")
    print(f" - Mode: {'HEADLESS' if args.headless else 'PASSIVE VIEWER'}")
    print("==================================================================\n")

    dt = model.opt.timestep

    def step_iteration():
        # A. Check for external 2D planar commands from ROS
        if joint_cmd_sub is not None:
            cmd = joint_cmd_sub.get_latest_command()
            if cmd is not None and len(cmd) > 0:
                print(f"[ROS2] Commanded planar displacement: {np.round(cmd, 3)}")

        # B. Receive real-robot joint state if hardware mode
        if args.update_state and bridge is not None:
            new_q, new_dq = bridge.get_latest_state()
            if new_q is not None:
                sync.set_state(data, new_q, new_dq, forward=True)

        # C. Servo virtual prismatic slider damping on both X and Y joints
        kd_joint = 20.0
        tau_x = -kd_joint * data.qvel[dof_x]
        tau_y = -kd_joint * data.qvel[dof_y]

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
        data.qfrc_applied[dof_x] += tau_x
        data.qfrc_applied[dof_y] += tau_y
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

                # Visualize plane and dynamic spring
                with v.lock():
                    v.user_scn.ngeom = 0
                    draw_visual_plane_and_spring(
                        v.user_scn,
                        p_init=p_init,
                        p_slider=data.xpos[slider_id],
                        p_ee=data.site_xpos[att_site_id],
                    )
                v.sync()
                time.sleep(0.001)

    if bridge is not None:
        bridge.stop()
    print("[INFO] Execution completed cleanly.")


if __name__ == "__main__":
    main()
