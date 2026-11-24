"""Single-owner numerical VMC, extracted from H5_grasp_double_spring.py.

The arm is integrated only in simulation. In real mode MjData contains measured
arm joints. PAD is a rigid site 0.262 m from the flange along the tool axis;
neither its position nor the VMC calculation reads gripper feedback.
"""

from pathlib import Path
import os
import sys

import mujoco
import numpy as np

# Support the thesis workspace layout as well as an installed mujoco_vmc.
for root in Path(__file__).resolve().parents:
    library = root / "mujoco-vmc-main"
    if (library / "mujoco_vmc").is_dir() and str(library) not in sys.path:
        sys.path.insert(0, str(library))

from mujoco_vmc import (LinearDamper, MuJoCoSite, ObjectState, StaticObject,
                        TanhSpring, VirtualConnection, VirtualMechanism,
                        add_joint_limit_springs)
from H5_grasp_double_spring import (FLANGE_Z, N_PAIRS, rot_x, rot_y, rot_z, rotation_angle)
from vmc_fields import FunnelRepulsion, PlaneRepulsion, camera_repulsion
from vmc_common import draw_segment, draw_sphere
from .contracts import DROP, HOME, PICK, Kinematics, fresh


def resolve_scene(config):
    if config.scene:
        scene = Path(config.scene).expanduser().resolve()
        if not scene.is_file():
            raise FileNotFoundError(f"Scene not found: {scene}")
        return scene
    candidates = []
    if os.environ.get("MUJOCO_MENAGERIE_PATH"):
        root = Path(os.environ["MUJOCO_MENAGERIE_PATH"]).expanduser()
        candidates += [root / "scene_fr3_robotiq.xml",
                       root / "fr3_robotiq_2f_140/scene_fr3_robotiq.xml"]
    for root in Path(__file__).resolve().parents:
        candidates += [root / "fr3_robotiq_2f_140/scene_fr3_robotiq.xml",
                       root / "examples/thesis/fr3_robotiq/scene_h5.xml"]
    for scene in candidates:
        if scene.is_file():
            return scene
    raise FileNotFoundError("Set scene in the JSON configuration to the FR3 + Robotiq XML")


class VmcEngine:
    def __init__(self, config, simulation=True):
        self.c, self.simulation = config, simulation
        self.scene = resolve_scene(config)
        spec = mujoco.MjSpec.from_file(str(self.scene))
        link7 = spec.body("fr3_link7")
        self.tcp_local = np.array([0., 0., FLANGE_Z + config.offset])
        self.pad_local = np.array([0., 0., FLANGE_Z + config.pad_offset])
        self.pad_from_tcp_local = self.pad_local - self.tcp_local
        axis = rot_z(np.deg2rad(config.tool_yaw)) @ np.array([1., 0., 0.])
        self.local = [self.tcp_local + config.arm_length * axis,
                      self.tcp_local - config.arm_length * axis,
                      self.tcp_local - np.array([0., 0., config.p3_length])]
        link7.add_site(name="graph_tcp", pos=self.tcp_local.tolist(), size=[.01, 0, 0])
        link7.add_site(name="graph_pad", pos=self.pad_local.tolist(), size=[.008, 0, 0],
                       rgba=[0., .6, 1., 1.])
        for i, p in enumerate(self.local):
            link7.add_site(name=f"graph_p{i+1}", pos=p.tolist(), size=[.01, 0, 0])
        spec.body("fr3_link6").add_site(name="graph_wrist", pos=[0, 0, 0], size=[.01, 0, 0])
        self.model = spec.compile()
        self.model.opt.timestep = config.timestep
        self.model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION
        self.data = mujoco.MjData(self.model)
        try:
            mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        except KeyError:
            pass
        self.arm_names = [f"fr3_joint{i}" for i in range(1, 8)]
        self.arm_q = [int(self.model.joint(n).qposadr[0]) for n in self.arm_names]
        self.arm_v = [int(self.model.joint(n).dofadr[0]) for n in self.arm_names]
        self.tcp_id = self.model.site("graph_tcp").id
        self.pad_id = self.model.site("graph_pad").id
        self.point_ids = [self.model.site(f"graph_p{i}").id for i in (1, 2, 3)]
        self.wrist_id = self.model.site("graph_wrist").id
        self.tcp_site = MuJoCoSite(self.tcp_id, "TCP")
        mujoco.mj_forward(self.model, self.data)
        self.targets = []
        attractors = []
        for i, sid in enumerate(self.point_ids):
            target = StaticObject(ObjectState(np.zeros(3), linear_velocity=np.zeros(3)), name=f"Q{i+1}")
            self.targets.append(target)
            attractors.append(VirtualConnection(source=MuJoCoSite(sid), target=target, components=[
                TanhSpring(stiffness=config.stiffness/N_PAIRS, max_force=config.max_force/N_PAIRS),
                TanhSpring(stiffness=config.soft_stiffness/N_PAIRS, max_force=config.soft_force/N_PAIRS),
                LinearDamper(damping=config.damping/N_PAIRS)], name=f"attractor_{i+1}"))
        self.attractor = VirtualMechanism(connections=attractors)
        self.goal_anchor = StaticObject(ObjectState(np.zeros(3), linear_velocity=np.zeros(3)), name="goal")
        self.table_anchor = StaticObject(ObjectState(np.zeros(3), linear_velocity=np.zeros(3)), name="table")
        self.funnel = FunnelRepulsion(0., config.funnel_rho0, config.funnel_slope,
                                      config.funnel_stiffness, config.funnel_force, config.field_damping)
        self.table = PlaneRepulsion([0., 0., 1.], config.table_stiffness, config.table_d0,
                                    config.table_force, config.field_damping)
        fields = [VirtualConnection(self.tcp_site, self.goal_anchor, [self.funnel], name="funnel"),
                  VirtualConnection(self.tcp_site, self.table_anchor, [self.table], name="table")]
        camera_pos = config.camera_pos
        if camera_pos is None:
            try:
                camera_id = self.model.body("zivid_camera").id
                camera_pos = self.data.xpos[camera_id] + self.data.xmat[camera_id].reshape(3, 3) @ [0., 0., -.08]
            except KeyError:
                pass
        if camera_pos is not None and config.camera_force > 0:
            anchor = StaticObject(ObjectState(np.array(camera_pos)), name="camera")
            for sid in (self.tcp_id, self.wrist_id):
                fields.append(VirtualConnection(MuJoCoSite(sid), anchor,
                              [camera_repulsion(config.camera_force, config.camera_sigma)], name="camera"))
        self.fields = VirtualMechanism(connections=fields)
        big, small = config.joint_limit_torque
        self.limits = add_joint_limit_springs(self.model, tolerance=config.joint_limit_tolerance,
                    max_torque=[big]*4 + [small]*3, damping=config.joint_limit_damping, joint_names=self.arm_names)
        self.torque_range = np.array([self.model.actuator_forcerange[self.model.actuator(n).id]
                                      for n in self.arm_names])
        self.torque_limited = np.array([self.model.actuator_forcelimited[self.model.actuator(n).id]
                                        for n in self.arm_names], dtype=bool)
        self.robot_stamp_ns = 0
        self.initialised = False
        self.home_pad = self.pad_position()
        self.orientation = np.eye(3)
        self.goal = self.home_pad.copy()
        self.hold_tcp = None
        self.hold_rotation = None
        self.floor_reference = None
        self.floor_z = 0.

    def pad_position(self):
        """Rigid PAD point; +tool Z points downwards in the grasping pose."""
        return self.data.site_xpos[self.pad_id].copy()

    def draw(self, scene):
        """Reuse Antonio's virtual spring/target drawing; no physics modification."""
        for sid, target in zip(self.point_ids, self.targets):
            point = target.state(self.model, self.data).position
            draw_sphere(scene, point, .012, [1., .8, 0., 1.])
            draw_segment(scene, self.data.site_xpos[sid], point, .003, [1., .2, .2, 1.])
        draw_sphere(scene, self.goal, .012, [0., 1., 0., 1.])
        draw_sphere(scene, self.pad_position(), .008, [0., .6, 1., 1.])

    def set_robot_state(self, q, dq, stamp_ns):
        q, dq = np.asarray(q, dtype=float), np.asarray(dq, dtype=float)
        if q.shape != (7,) or dq.shape != (7,) or not np.isfinite(q).all() or not np.isfinite(dq).all():
            raise ValueError("Expected seven finite measured positions and velocities")
        self.data.qpos[self.arm_q], self.data.qvel[self.arm_v] = q, dq
        self.robot_stamp_ns = stamp_ns
        mujoco.mj_forward(self.model, self.data)

    def _initialise_pose(self):
        self.home_pad = self.pad_position()
        current = self.data.site_xmat[self.tcp_id].reshape(3, 3)
        if self.c.target_rpy is None:
            self.orientation = rot_z(np.deg2rad(self.c.target_yaw)) @ current
        else:
            roll, pitch, yaw = np.deg2rad(self.c.target_rpy)
            self.orientation = (rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)
                                @ np.diag([1., -1., -1.]) @ rot_z(np.deg2rad(-self.c.tool_yaw)))
        if np.rad2deg(rotation_angle(current, self.orientation)) > self.c.max_start_angle:
            raise ValueError("Desired orientation exceeds max_start_angle")
        self.goal = self.home_pad.copy()
        self.initialised = True

    def step(self, now_ns, reference=None):
        robot_valid = self.simulation or fresh(self.robot_stamp_ns, now_ns, self.c.state_timeout)
        if robot_valid and not self.initialised:
            self._initialise_pose()
        ref_valid = (self.initialised and reference is not None and reference.valid
                     and reference.frame_id == self.c.frame_id and reference.kind in (HOME, PICK, DROP)
                     and fresh(reference.stamp_ns, now_ns, self.c.reference_timeout))
        reason = ""
        if ref_valid and not self.simulation and reference.simulated:
            ref_valid, reason = False, "Simulated reference cannot control the physical arm"
        tcp = self.data.site_xpos[self.tcp_id].copy()
        pad = self.pad_position()
        pad_offset_world = pad - tcp
        if ref_valid:
            self.hold_tcp = None
            self.goal = self.home_pad.copy() if reference.kind == HOME else np.array(reference.position)
            rotation = self.orientation
            target_tcp = self.goal - rotation @ self.pad_from_tcp_local
            if self.floor_reference != reference.reference_id:
                self.floor_reference = reference.reference_id
                self.floor_z = min(reference.carry_z, float(pad[2]))
            self.floor_z = (min(reference.carry_z, self.floor_z + self.c.floor_speed*self.c.timestep)
                           if self.c.floor_speed > 0 else reference.carry_z)
            self.funnel.z_cap = self.floor_z
            self.funnel.offset = self.table.offset = pad_offset_world
            self.goal_anchor.set_state(ObjectState(self.goal, linear_velocity=np.zeros(3)))
            self.table_anchor.set_state(ObjectState([0., 0., reference.table_z], linear_velocity=np.zeros(3)))
        else:
            if self.hold_tcp is None:
                self.hold_tcp = tcp.copy()
                self.hold_rotation = self.data.site_xmat[self.tcp_id].reshape(3, 3).copy()
                self.goal = pad.copy()
            target_tcp, rotation = self.hold_tcp, self.hold_rotation
            reason = reason or ("Robot state stale" if not robot_valid else "Holding: reference unavailable or invalid")
        for target, local in zip(self.targets, self.local):
            target.set_state(ObjectState(target_tcp + rotation @ (local-self.tcp_local), linear_velocity=np.zeros(3)))
        self.data.qfrc_applied[:] = 0.
        if robot_valid:
            self.attractor.apply(self.model, self.data)
            if ref_valid:
                self.fields.apply(self.model, self.data)
            self.limits.apply(self.model, self.data)
        torques = self.data.qfrc_applied[self.arm_v].copy()
        for i, limited in enumerate(self.torque_limited):
            if limited:
                torques[i] = np.clip(torques[i], *self.torque_range[i])
        if not np.isfinite(torques).all():
            raise RuntimeError("Non-finite VMC torque")
        if self.simulation:
            self.data.qfrc_applied[self.arm_v] = torques
            self.data.qfrc_applied[:] += self.data.qfrc_bias
            mujoco.mj_step(self.model, self.data)
            mujoco.mj_forward(self.model, self.data)
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise RuntimeError("Non-finite model state")
        kinematics = Kinematics(now_ns, self.c.frame_id, reference.reference_id if reference else 0,
                    robot_valid, bool(ref_valid), tuple(self.data.site_xpos[self.tcp_id]), tuple(self.pad_position()),
                    tuple(self.goal), float(np.linalg.norm(self.tcp_site.state(self.model, self.data).linear_velocity)),
                    tuple(tuple(self.data.site_xpos[sid]) for sid in self.point_ids),
                    tuple(tuple(t.state(self.model, self.data).position) for t in self.targets), reason, self.simulation)
        return torques, kinematics
