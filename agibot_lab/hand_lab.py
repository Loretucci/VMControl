"""Simulate a free five-finger VMC grasp of a sphere with the right O12."""

import argparse
from pathlib import Path
import threading
import time

import mujoco
import numpy as np

import power_sphere
from o12_trajectory import JOINT_NAMES, MOTOR_NAMES, write_trajectory


SCENE = Path(__file__).resolve().parent / "model/assets/MJCF/scene_right.xml"
TRAJECTORY_INTERVAL = 0.02  # Sample every 20 ms for the optional position replay.


# Command-line options and scene
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gains", choices=power_sphere.GAINS, default="baseline",
                        help="O12 tuning or Power sphere values from Table I")
    parser.add_argument("--terminals", choices=("projected", "sliding-index", "sliding-all"),
                        default="sliding-index", help="Terminal geometry (default: sliding-index)")
    parser.add_argument("--grasp", choices=("power-sphere",), help=argparse.SUPPRESS)
    parser.add_argument("--sliding-index", action="store_const", const="sliding-index", dest="terminals",
                        help=argparse.SUPPRESS)
    parser.add_argument("--no-thumb-opposition", action="store_true",
                        help="Remove only the two thumb torsional springs for comparison")
    parser.add_argument("--inspect", action="store_true", help="Print the model and exit")
    parser.add_argument("--headless", action="store_true", help="Run without a window")
    parser.add_argument("--duration", type=float, help="Simulated seconds (headless default: 10)")
    parser.add_argument("--release-time", type=float, default=5.0,
                        help="Time in seconds to remove sphere support (default: 5)")
    parser.add_argument("--sphere-mass-g", type=float, default=3.0, help="Sphere mass (default: 3 g)")
    parser.add_argument("--no-hand-gravcomp", action="store_true",
                        help="Disable gravity compensation on the hand")
    parser.add_argument("--noslip-iterations", type=int, default=3,
                        help="Maximum NoSlip solver iterations (default: 3; 0 disables it)")
    parser.add_argument("--export-trajectory", type=Path, metavar="CSV",
                        help="Export active-joint angles for a separate ROS 2 position-replay trial")
    args = parser.parse_args()
    for value, flag in ((args.duration, "--duration"), (args.sphere_mass_g, "--sphere-mass-g")):
        if value is not None and (not np.isfinite(value) or value <= 0):
            parser.error(f"{flag} must be finite and positive")
    if not np.isfinite(args.release_time) or args.release_time < 0:
        parser.error("--release-time must be finite and nonnegative")
    if args.noslip_iterations < 0:
        parser.error("--noslip-iterations must be nonnegative")
    if args.export_trajectory and args.inspect:
        parser.error("--export-trajectory requires a simulation run")
    if args.export_trajectory and args.export_trajectory.exists():
        parser.error("--export-trajectory requires a new output file")
    return args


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


def build_model(args):
    spec = mujoco.MjSpec.from_file(str(SCENE))
    for joint in spec.joints:
        if joint.name.startswith("R_"):
            joint.margin = power_sphere.JOINT_LIMIT_MARGIN
    power_sphere.add_grasp_sites(spec)
    palm = spec.body("R_palm")
    sphere_position = np.empty(3)
    mujoco.mju_rotVecQuat(sphere_position, np.asarray(power_sphere.PALM_CENTER), palm.quat)
    sphere_position += palm.pos
    add_supported_sphere(spec, sphere_position, power_sphere.RADIUS,
                         args.sphere_mass_g / 1000.0, [0.65, 0.2, 0.7, 0.45])

    # Short contact response time for the light, initially supported sphere.
    sphere_geom = spec.geom("test_sphere")
    sphere_geom.priority = 1
    sphere_geom.solref = [0.003, 1.0]
    sphere_geom.solimp = [0.95, 0.99, 0.001, 0.5, 2]

    for joint_name, motor_name in zip(JOINT_NAMES, MOTOR_NAMES):
        # Some joints relied on position-command limits in the original model.
        spec.joint(joint_name).limited = True
        motor = spec.actuator(motor_name)
        motor.set_to_motor()
        motor.gear[:] = [1, 0, 0, 0, 0, 0]
        motor.ctrlrange[:] = motor.forcerange
    spec.option.gravity = [0, 0, -9.81]
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 3.0
    spec.option.noslip_iterations = args.noslip_iterations
    for body in spec.bodies:
        if body.name.startswith("R_"):
            body.gravcomp = 0.0 if args.no_hand_gravcomp else 1.0
    return spec.compile()


# Joint-space commands and passive couplings
class MotorCommands:
    def __init__(self, model, thumb_opposition):
        self.motor_ids = np.array([model.actuator(name).id for name in MOTOR_NAMES])
        joints = model.actuator_trnid[self.motor_ids, 0]
        self.motor_dofs = model.jnt_dofadr[joints]
        self.motor_qpos = model.jnt_qposadr[joints]
        self.minimum, self.maximum = model.actuator_ctrlrange[self.motor_ids].T
        self.thumb_opposition = thumb_opposition
        thumb_ids = [model.joint(f"R_thumb_{name}_joint").id for name in ("roll", "abad")]
        self.thumb_qpos = model.jnt_qposadr[thumb_ids]
        self.thumb_dofs = model.jnt_dofadr[thumb_ids]
        self.couplings = []
        for eid in range(model.neq):
            if model.eq_type[eid] == mujoco.mjtEq.mjEQ_JOINT:
                child, parent = model.eq_obj1id[eid], model.eq_obj2id[eid]
                polynomial = model.eq_data[eid, :5].copy()
                self.couplings.append((child, parent, polynomial, np.polynomial.polynomial.polyder(polynomial)))

    def reset_passive_joints(self, model, data):
        """Start the passive joints on the manufacturer's coupling curves."""
        for child, parent, polynomial, _ in self.couplings:
            child_pos, parent_pos = model.jnt_qposadr[[child, parent]]
            parent_offset = data.qpos[parent_pos] - model.qpos0[parent_pos]
            data.qpos[child_pos] = model.qpos0[child_pos] + np.polynomial.polynomial.polyval(
                parent_offset, polynomial
            )

    def apply(self, model, data):
        """Reduce generalized forces to the 12 bounded actuator commands."""
        if self.thumb_opposition:
            data.qfrc_applied[self.thumb_dofs] += power_sphere.OPPOSITION_STIFFNESS * (
                power_sphere.OPPOSITION_REST - data.qpos[self.thumb_qpos]
            )
        for child, parent, _, derivative in self.couplings:
            # Virtual work for q_child=f(q_parent) adds f'(q_parent)*tau_child.
            child_dof, parent_dof = model.jnt_dofadr[[child, parent]]
            parent_pos = model.jnt_qposadr[parent]
            parent_offset = data.qpos[parent_pos] - model.qpos0[parent_pos]
            ratio = np.polynomial.polynomial.polyval(parent_offset, derivative)
            data.qfrc_applied[parent_dof] += ratio * data.qfrc_applied[child_dof]

        # Advanced indexing copies the requested torques before clearing the buffer.
        # Only the actuator commands should reach the MuJoCo integration step.
        requested = data.qfrc_applied[self.motor_dofs]
        data.qfrc_applied[:] = 0.0
        applied = np.clip(requested, self.minimum, self.maximum)
        data.ctrl[self.motor_ids] = applied
        return requested, applied


# Trial lifecycle and diagnostics
def print_model(model):
    """Resolve names from the compiled model, without assuming joint indices."""
    print(f"Scene: {SCENE}\nMuJoCo: {mujoco.__version__}")
    print(f"Position coordinates: {model.nq}; DoFs: {model.nv}; actuators: {model.nu}; "
          f"equality constraints: {model.neq}; sensors: {model.nsensor}")
    print("\nACTUATORS - command ranges and torque limits [N m]")
    for aid in range(model.nu):
        jid = int(model.actuator_trnid[aid, 0])
        lo, hi = model.actuator_ctrlrange[aid]
        f_lo, f_hi = model.actuator_forcerange[aid]
        print(f"  ctrl[{aid:2d}] {model.joint(jid).name:24s} "
              f"torque [N m]=[{lo: .3f}, {hi: .3f}] tau=[{f_lo: .3f}, {f_hi: .3f}]")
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


class GraspTrial:
    def __init__(self, model, args):
        self.model = model
        self.data = mujoco.MjData(model)
        self.motors = MotorCommands(model, not args.no_thumb_opposition)
        self.grasp = power_sphere.PowerSphere(model, power_sphere.GAINS[args.gains], args.terminals)
        self.release_time = args.release_time
        self.hold_id = model.equality("sphere_hold").id
        self.sphere_geom_id = model.geom("test_sphere").id
        sphere_joint = model.joint("sphere_free")
        sphere_qpos = int(sphere_joint.qposadr[0])
        self.sphere_xyz = self.data.qpos[sphere_qpos:sphere_qpos + 3]
        self.record = args.export_trajectory is not None
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.motors.reset_passive_joints(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.grasp.reset(self.model, self.data)
        self.release_position = None
        self.max_displacement = 0.0
        self.peak_requested_torque = np.zeros(len(JOINT_NAMES))
        self.peak_applied_torque = np.zeros(len(JOINT_NAMES))
        self.saturated_steps = np.zeros(len(JOINT_NAMES), dtype=int)
        self.samples = []
        self.next_sample = 0.0
        self.record_sample()

    def record_sample(self):
        if self.record and self.data.time + 1e-10 >= self.next_sample:
            self.samples.append((float(self.data.time), self.data.qpos[self.motors.motor_qpos]))
            self.next_sample += TRAJECTORY_INTERVAL

    def step(self):
        model, data = self.model, self.data
        if data.time + 1e-10 >= self.release_time and data.eq_active[self.hold_id]:
            self.release_position = self.sphere_xyz.copy()
            self.report_grasp("Before release")
            data.eq_active[self.hold_id] = False
        data.qfrc_applied[:] = 0.0
        self.grasp.apply(model, data)
        requested, applied = self.motors.apply(model, data)
        mujoco.mj_step(model, data)
        np.maximum(self.peak_requested_torque, np.abs(requested), out=self.peak_requested_torque)
        actual = data.qfrc_actuator[self.motors.motor_dofs]
        np.maximum(self.peak_applied_torque, np.abs(actual), out=self.peak_applied_torque)
        self.saturated_steps += requested != applied
        if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
            raise RuntimeError("Non-finite state during simulation")
        if self.release_position is not None:
            displacement = np.linalg.norm(self.sphere_xyz - self.release_position)
            self.max_displacement = max(self.max_displacement, displacement)
        self.record_sample()

    def report_grasp(self, label):
        model, data = self.model, self.data
        mujoco.mj_forward(model, data)
        normal_forces = {}
        contact_force = np.empty(6)
        for contact_id, contact in enumerate(data.contact):
            geom_a, geom_b = contact.geom
            if contact.efc_address >= 0 and self.sphere_geom_id in (geom_a, geom_b):
                other_geom = geom_b if geom_a == self.sphere_geom_id else geom_a
                mujoco.mj_contactForce(model, data, contact_id, contact_force)
                if contact_force[0] > 1e-6:
                    body_name = model.body(model.geom_bodyid[other_geom]).name
                    normal_forces[body_name] = normal_forces.get(body_name, 0.0) + contact_force[0]
        print(f"{label} at t={data.time:.3f} s. Sphere center [m]: {self.sphere_xyz.round(6)}")
        print("Sphere contacts, normal forces [N]: " + (
            ", ".join(f"{name}={force:.3f}" for name, force in sorted(normal_forces.items()))
            if normal_forces else "none"
        ))
        print("Touch regions [N] (include all contacts in each region, not just the sphere):")
        for finger in power_sphere.FINGERS:
            adr = model.sensor(f"R_{finger}_tactile").adr[0]
            print(f"{finger}: {data.sensordata[adr]:.3f} N")

    def report_result(self):
        self.report_grasp("End")
        self.grasp.report(self.data, "End")
        if self.release_position is None:
            print("Sphere still held by the weld.")
        else:
            delta = self.sphere_xyz - self.release_position
            print(f"Displacement since release [mm]: final={1000 * np.linalg.norm(delta):.3f}, "
                  f"peak={1000 * self.max_displacement:.3f}, vertical={1000 * delta[2]:+.3f}")
        print("VMC joint torque peaks [N m]")
        for i, name in enumerate(JOINT_NAMES):
            print(f"  {name}: requested={self.peak_requested_torque[i]:.3f}, "
                  f"applied={self.peak_applied_torque[i]:.3f}, saturated steps={self.saturated_steps[i]}")


# Viewer and entry point
def run_viewer(trial, duration):
    from mujoco import viewer

    model, data = trial.model, trial.data
    running = threading.Event()
    reset_requested = threading.Event()

    def key_callback(key):
        if key == ord(" "):
            if running.is_set():
                running.clear()
            else:
                running.set()
        if key == ord("R"):
            reset_requested.set()

    print("Viewer paused. SPACE: run/pause. R: reset trial. Close the window to exit.")
    with viewer.launch_passive(model, data, key_callback=key_callback) as window:
        with window.lock():
            window.cam.lookat[:] = [0.045, 0.1, 0.110]
            window.cam.distance = 0.38
            window.cam.azimuth = 166
            window.cam.elevation = -12
            window.opt.sitegroup[:] = 1
            # Hide the visual touch volumes while leaving sensing enabled.
            window.opt.sitegroup[3] = 0
        previous_time = data.time
        while window.is_running() and data.time < duration:
            start = time.perf_counter()
            with window.lock():
                if reset_requested.is_set() or data.time < previous_time:
                    reset_requested.clear()
                    running.clear()
                    trial.reset()
                    print("Trial reset. SPACE: start from the open hand.")
                if running.is_set():
                    trial.step()
                trial.grasp.draw(model, data, window.user_scn)
                previous_time = data.time
            window.sync()
            period = model.opt.timestep if running.is_set() else 1 / 30
            time.sleep(max(0.0, period - (time.perf_counter() - start)))


def main():
    args = parse_args()
    model = build_model(args)
    trial = GraspTrial(model, args)
    print_model(model)
    print(f"Free grasp, 12 torque actuators, gains={args.gains}, terminals={args.terminals}, "
          f"thumb opposition={not args.no_thumb_opposition}.")
    print(f"Sphere: {2 * power_sphere.RADIUS * 1000:g} mm, {args.sphere_mass_g:g} g. "
          f"Support release: {args.release_time:.2f} s. NoSlip: {args.noslip_iterations}.")
    trial.grasp.report(trial.data, "Open hand")
    if args.inspect:
        return

    duration = args.duration if args.duration is not None else (10.0 if args.headless else np.inf)
    if args.headless:
        while trial.data.time + 1e-10 < duration:
            trial.step()
    else:
        run_viewer(trial, duration)
    trial.report_result()
    if args.export_trajectory:
        correction = write_trajectory(args.export_trajectory, trial.samples)
        print(f"Exported {len(trial.samples)} angle samples to {args.export_trajectory}. "
              f"Largest correction to SDK angle limits: {correction:.6f} rad.")


if __name__ == "__main__":
    main()
