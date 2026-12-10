"""Test VMC grasps on the O12 right hand in MuJoCo.

The viewer starts paused. Space toggles simulation and R resets the trial.
The physical sphere is initially held in place while the fingers close.
In power-sphere mode, a fixed virtual template guides all five fingers.
This mode starts fully open, with all twelve actuators controlled in torque.
"""

import argparse
from pathlib import Path
import threading
import time

import mujoco
import numpy as np
import power_sphere
from mujoco_vmc import (
    LinearDamper,
    MuJoCoSite,
    ObjectState,
    RobotStateSynchronizer,
    TanhSpring,
    VirtualConnection,
    VirtualMechanism,
    StaticObject,
    resolve_menagerie_path,
)


SCENE = Path(__file__).resolve().parent / "model/assets/MJCF/scene_right.xml"
RELEASE_TIME = 0.8  # Simulated seconds.
VMC_JOINTS = ("index_mcp", "thumb_mcp")

def build_site(
    spec,
):
   
    index_spec = spec.body("R_index_mcp_link")
    thumb_spec = spec.body("R_thumb_mcp_link")

    index_spec.add_site(name="index_vmc_point", pos=[0, 0, 0.03], size=[0.003, 0.0, 0.0], rgba=[1.0, 0.0, 0.0, 0.8], group=0)
    thumb_spec.add_site(name="thumb_vmc_point", pos=[0, 0, 0.04], size=[0.003, 0.0, 0.0], rgba=[0.0, 1.0, 0.0, 0.8], group=0)


def build_target(ind_pos, thu_pos):
    """Provide two stationary targets for the original pinch."""
    ind_target = StaticObject(ObjectState(position=ind_pos, linear_velocity=np.zeros(3)), name="target_ind")
    thu_target = StaticObject(ObjectState(position=thu_pos, linear_velocity=np.zeros(3)), name="target_thu")
    return ind_target, thu_target


def build_pinch_mechanism(model):
    index_target, thumb_target = build_target(
        [0.020432, 0.126854, 0.141133], [0.063342, 0.126361, 0.085253]
    )
    return VirtualMechanism([
        VirtualConnection(
            source=MuJoCoSite(model.site("index_vmc_point").id, "ref_ind_site"),
            target=index_target,
            components=[TanhSpring(1000, 10), LinearDamper(15)],
            name="index_spring",
        ),
        VirtualConnection(
            source=MuJoCoSite(model.site("thumb_vmc_point").id, "ref_thu_site"),
            target=thumb_target,
            components=[TanhSpring(1000, 10), LinearDamper(15)],
            name="thumb_spring",
        ),
    ])


def add_supported_sphere(spec, position, radius, mass_kg, rgba):
    sphere = spec.worldbody.add_body(name="sphere_body", pos=position)
    sphere.add_freejoint(name="sphere_free")
    sphere.add_geom(
        name="test_sphere",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[radius, 0, 0],
        mass=mass_kg,
        friction=[1.0, 0.005, 0.001],
        rgba=rgba,
    )
    spec.add_equality(
        name="sphere_hold",
        type=mujoco.mjtEq.mjEQ_WELD,
        objtype=mujoco.mjtObj.mjOBJ_BODY,
        name1="world",
        name2="sphere_body",
        # Anchor, world-to-sphere translation, identity quaternion, torque scale.
        data=[0, 0, 0, *position, 1, 0, 0, 0, 1],
        active=True,
        solref=[0.003, 1.0],
    )


def print_model(model, motor_ids):
    """Resolve names from the compiled model, without assuming joint indices."""
    print(f"Scene: {SCENE}\nMuJoCo: {mujoco.__version__}")
    print(f"Position coordinates: {model.nq}; DoFs: {model.nv}; actuators: {model.nu}; "
          f"equality constraints: {model.neq}; sensors: {model.nsensor}")
    print("\nACTUATORS - command ranges and torque limits [N m]")
    for aid in range(model.nu):
        jid = int(model.actuator_trnid[aid, 0])
        lo, hi = model.actuator_ctrlrange[aid]
        f_lo, f_hi = model.actuator_forcerange[aid]
        command, units = ("torque", "N m") if aid in motor_ids else ("position", "rad")
        print(f"  ctrl[{aid:2d}] {model.joint(jid).name:24s} "
              f"{command} [{units}]=[{lo: .3f}, {hi: .3f}] tau=[{f_lo: .3f}, {f_hi: .3f}]")
    print("\nCOUPLED JOINTS - no independent actuator")
    for eid in range(model.neq):
        if model.eq_type[eid] == mujoco.mjtEq.mjEQ_JOINT:
            child, parent = int(model.eq_obj1id[eid]), int(model.eq_obj2id[eid])
            print(f"  {model.joint(child).name} <- {model.joint(parent).name}")
    print("\nTOUCH REGIONS - scalar normal force [N]")
    for sid in range(model.nsensor):
        if model.sensor_type[sid] == mujoco.mjtSensor.mjSENS_TOUCH:
            site = model.site(int(model.sensor_objid[sid]))
            print(f"  {model.sensor(sid).name}: site={site.name}, "
                  f"body={model.body(int(site.bodyid[0])).name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grasp", choices=("pinch", "power-sphere"), default="pinch",
                        help="Two-finger pinch or five-finger power-sphere test (default: pinch)")
    parser.add_argument("--inspect", action="store_true", help="Print model and exit")
    parser.add_argument("--headless", action="store_true", help="Run without a window")
    parser.add_argument("--duration", type=float, default=None,
                        help="Simulated seconds (headless: pinch 5, power-sphere 10; viewer: unlimited)")
    parser.add_argument("--release-time", type=float, default=None,
                        help="Seconds before removing sphere support (pinch: 0.8, power-sphere: 5)")
    parser.add_argument("--sphere-mass-g", type=float, default=3.0,
                        help="Physical sphere mass in grams (default: 3)")
    parser.add_argument("--no-hand-gravcomp", action="store_true",
                        help="Disable gravity compensation on the hand")
    parser.add_argument("--noslip-iterations", type=int, default=3,
                        help="Maximum NoSlip solver iterations (default: 3; 0 disables it)")
    args = parser.parse_args()
    if args.duration is not None and (not np.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration must be finite and positive")
    if not np.isfinite(args.sphere_mass_g) or args.sphere_mass_g <= 0:
        parser.error("--sphere-mass-g must be finite and positive")
    if args.noslip_iterations < 0:
        parser.error("--noslip-iterations must be nonnegative")
    if args.release_time is not None and (not np.isfinite(args.release_time) or args.release_time < 0):
        parser.error("--release-time must be finite and nonnegative")

    template_trial = args.grasp == "power-sphere"
    release_time = args.release_time if args.release_time is not None else (5.0 if template_trial else RELEASE_TIME)
    vmc_joints = power_sphere.VMC_JOINTS if template_trial else VMC_JOINTS
    spec = mujoco.MjSpec.from_file(str(SCENE))
    if template_trial:
        for joint in spec.joints:
            if joint.name.startswith("R_"):
                joint.margin = power_sphere.JOINT_LIMIT_MARGIN
        power_sphere.add_template(spec)
        palm = spec.body("R_palm")
        sphere_position = np.empty(3)
        mujoco.mju_rotVecQuat(sphere_position, np.asarray(power_sphere.PALM_CENTER), palm.quat)
        sphere_position += palm.pos
        add_supported_sphere(spec, sphere_position, power_sphere.RADIUS,
                             args.sphere_mass_g / 1000.0, [0.65, 0.2, 0.7, 0.45])
        # The light sphere and its temporary weld otherwise allow deep soft
        # contacts. Use a shorter contact response time for this experiment.
        sphere_geom = spec.geom("test_sphere")
        sphere_geom.priority = 1
        sphere_geom.solref = [0.003, 1.0]
        sphere_geom.solimp = [0.95, 0.99, 0.001, 0.5, 2]
        for name in vmc_joints:
            # Index/middle ab/adduction relied on position-command limits in
            # the original model. Enforce the same angle ranges in torque mode.
            spec.joint(f"R_{name}_joint").limited = True
    else:
        build_site(spec)
        add_supported_sphere(spec, [0.066503, 0.122450, 0.165562], 0.008,
                             args.sphere_mass_g / 1000.0, [0.9, 0.6, 0.1, 1])
    motor_names = [f"R_{name}_actuator" for name in vmc_joints]
    for name in motor_names:
        motor = spec.actuator(name)
        motor.set_to_motor()
        motor.gear[:] = [1, 0, 0, 0, 0, 0]  # Unit transmission on the hinge axis.
        motor.ctrlrange[:] = motor.forcerange  # Replace angle limits with torque limits.
    spec.option.gravity = [0, 0, -9.81]
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 3.0
    spec.option.noslip_iterations = args.noslip_iterations
    hand_gravcomp = 0.0 if args.no_hand_gravcomp else 1.0
    for body in spec.bodies:
        if body.name.startswith("R_"):
            body.gravcomp = hand_gravcomp

    model = spec.compile()
    motor_ids = np.array([model.actuator(name).id for name in motor_names])
    motor_joint_ids = model.actuator_trnid[motor_ids, 0]
    motor_dofs = model.jnt_dofadr[motor_joint_ids]
    min_torque, max_torque = model.actuator_ctrlrange[motor_ids].T

    mechanism = power_sphere.PowerSphere(model) if template_trial else build_pinch_mechanism(model)
    data = mujoco.MjData(model)
    initial_positions = {} if template_trial else {
        "index_abad": 0.1783,
        "index_mcp": 0.4815,
        "index_pip": 0.3264,
        "thumb_roll": 0.2461,
        "thumb_abad": -0.3350,
        "thumb_mcp": -0.3174,
        "thumb_pip": -0.2987,
    }

    default_duration = 10.0 if template_trial else 5.0
    duration = args.duration if args.duration is not None else (default_duration if args.headless else np.inf)
    hold_id = model.equality("sphere_hold").id
    sphere_geom_id = model.geom("test_sphere").id
    sphere_joint = model.joint("sphere_free")
    sphere_qpos = int(sphere_joint.qposadr[0])
    sphere_dof = int(sphere_joint.dofadr[0])
    sphere_xyz = data.qpos[sphere_qpos:sphere_qpos + 3]
    release_position = None
    max_displacement = 0.0
    peak_requested_torque = np.zeros(len(motor_ids))
    peak_applied_torque = np.zeros(len(motor_ids))
    saturated_steps = np.zeros(len(motor_ids), dtype=int)

    def reset_trial():
        nonlocal release_position, max_displacement
        mujoco.mj_resetData(model, data)
        for name, angle in initial_positions.items():
            joint = model.joint(f"R_{name}_joint")
            data.qpos[joint.qposadr[0]] = angle
            if name not in vmc_joints:
                actuator = model.actuator(f"R_{name}_actuator")
                data.ctrl[actuator.id] = angle
        if template_trial:
            mechanism.reset(model, data)
        else:
            mujoco.mj_forward(model, data)
        release_position = None
        max_displacement = 0.0
        peak_requested_torque.fill(0.0)
        peak_applied_torque.fill(0.0)
        saturated_steps.fill(0)

    reset_trial()
    print_model(model, motor_ids)
    print(f"\nFixed palm; hand gravcomp: {hand_gravcomp:g}; "
          f"NoSlip iterations: {model.opt.noslip_iterations}.")
    print(f"Sphere mass: {args.sphere_mass_g:g} g; release at {release_time:.2f} s.")
    if template_trial:
        print(f"Physical power sphere: diameter {2 * power_sphere.RADIUS * 1000:g} mm; "
              f"center in R_palm [m]: {power_sphere.PALM_CENTER}.")
        print(f"Fixed VMC template radius: {power_sphere.TARGET_RADIUS * 1000:g} mm.")
        print(f"Fully open start; torque VMC on all 12 actuators; "
              f"attraction ramp: {power_sphere.CLOSURE_RAMP_TIME:g} s.")
        print(f"Thumb opposition springs: k={power_sphere.OPPOSITION_STIFFNESS:g} N m/rad; "
              f"rest angles [rad]: {power_sphere.OPPOSITION_REST}.")
        mechanism.report(data, "Open hand")
    else:
        print("VMC through the index and thumb MCP torque motors.")
    if args.inspect:
        return

    def report_grasp(label):
        mujoco.mj_forward(model, data)
        normal_forces = {}
        contact_force = np.empty(6)
        for contact_id, contact in enumerate(data.contact):
            geom_a, geom_b = contact.geom
            if contact.efc_address >= 0 and sphere_geom_id in (geom_a, geom_b):
                other_geom = geom_b if geom_a == sphere_geom_id else geom_a
                mujoco.mj_contactForce(model, data, contact_id, contact_force)
                if contact_force[0] > 1e-6:
                    body_name = model.body(model.geom_bodyid[other_geom]).name
                    normal_forces[body_name] = normal_forces.get(body_name, 0.0) + contact_force[0]
        print(f"{label} at t={data.time:.3f} s. Sphere center [m]: {sphere_xyz.round(6)}")
        print("Sphere contacts, normal forces [N]: " + (
            ", ".join(f"{name}={force:.3f}" for name, force in sorted(normal_forces.items()))
            if normal_forces else "none"
        ))
        print("Touch regions [N] (include all contacts in each region, not just the sphere):")
        for finger in power_sphere.FINGERS if template_trial else ("index", "thumb"):
            adr = model.sensor(f"R_{finger}_tactile").adr[0]
            print(f"{finger}: {data.sensordata[adr]:.3f} N")

    def report_result():
        report_grasp("End")
        if template_trial:
            mechanism.report(data, "End")
        if release_position is None:
            print("Sphere still held by the weld.")
        if release_position is not None:
            displacement = sphere_xyz - release_position
            print(f"Displacement since release [mm]: final={1000 * np.linalg.norm(displacement):.3f}, "
                  f"peak={1000 * max_displacement:.3f}, vertical={1000 * displacement[2]:+.3f}")
        print("VMC joint torque peaks [N m]")
        for i, name in enumerate(vmc_joints):
            print(f"  {name}: requested={peak_requested_torque[i]:.3f}, "
                  f"applied={peak_applied_torque[i]:.3f}, saturated steps={saturated_steps[i]}")

    def step():
        nonlocal release_position, max_displacement
        if data.time >= release_time and data.eq_active[hold_id]:
            release_position = sphere_xyz.copy()
            report_grasp("Before release")
            data.eq_active[hold_id] = False
        data.qfrc_applied[:] = 0.0
        mechanism.apply(model, data)
        # Integer-array indexing takes an independent copy of the motor torques.
        requested_torque = data.qfrc_applied[motor_dofs]
        data.qfrc_applied[:] = 0.0
        command_torque = np.clip(requested_torque, min_torque, max_torque)
        data.ctrl[motor_ids] = command_torque
        mujoco.mj_step(model, data)
        np.maximum(peak_requested_torque, np.abs(requested_torque), out=peak_requested_torque)
        np.maximum(peak_applied_torque, np.abs(data.qfrc_actuator[motor_dofs]), out=peak_applied_torque)
        saturated_steps[:] += requested_torque != command_torque
        if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
            raise RuntimeError("Non-finite state during simulation")
        if release_position is not None:
            displacement = np.linalg.norm(sphere_xyz - release_position)
            max_displacement = max(max_displacement, displacement)

    if args.headless:
        while data.time < duration:
            step()
        print(f"Completed {data.time:.3f} simulated seconds; "
              f"max |hand qvel|={np.max(np.abs(data.qvel[:sphere_dof])):.6g} rad/s")
        report_result()
        return

    from mujoco import viewer
    running = threading.Event()
    reset_requested = threading.Event()

    def key_callback(key):
        if key == ord(" "):
            if running.is_set():
                running.clear()
            else:
                running.set()
        elif key == ord("R"):
            reset_requested.set()

    print("Viewer paused. SPACE: run/pause. R: reset trial. Close the window to exit.")
    with viewer.launch_passive(model, data, key_callback=key_callback) as window:
        with window.lock():
            if template_trial:
                window.cam.lookat[:] = [0.045, 0.1, 0.110]
                window.cam.distance = 0.38
                window.cam.azimuth = 166
                window.cam.elevation = -12
            else:
                window.cam.lookat[:] = [0.0, 0.1, 0.10]
                window.cam.distance = 0.45
                window.cam.azimuth = 135
                window.cam.elevation = -20
            window.opt.sitegroup[:] = 1  # Show the manufacturer's sensor sites.
            if template_trial:
                # The touch-volume boxes obscure the inner fingertip surfaces.
                # Hide only their visualization; sensing stays enabled.
                window.opt.sitegroup[3] = 0
        previous_time = data.time
        while window.is_running() and data.time < duration:
            start = time.perf_counter()
            with window.lock():
                # The viewer's native Reset can rewind time during window.sync().
                if reset_requested.is_set() or data.time < previous_time:
                    reset_requested.clear()
                    running.clear()
                    reset_trial()
                    start_pose = "open hand" if template_trial else "pregrasp"
                    print(f"Trial reset. SPACE: start from the {start_pose}.")
                if running.is_set():
                    step()
                previous_time = data.time
            window.sync()
            period = model.opt.timestep if running.is_set() else 1 / 30
            time.sleep(max(0, period - (time.perf_counter() - start)))
    report_result()


if __name__ == "__main__":
    main()
