"""Power-sphere control for the AGIBOT hand around a physical test sphere.

Adapted from Vanderheyden et al., Grasping by interconnection, sections III-C
and III-D. The sliding terminals are approximated by radial projections.
Thumb opposition, plane alignment and the attraction ramp are O12 adaptations.
"""

import mujoco
import numpy as np


FINGERS = ("thumb", "index", "middle", "ring", "pinky")
PHALANGES = ("dip", "pip", "mcp")
TEMPLATE_NAME = "power_sphere_template"
# Sphere center in R_palm, with X facing the object. This is the upper palmar
# grasp region, not the centroid of the CAD mesh (which includes the wrist).
PALM_CENTER = (0.065, 0.0, 0.120)
RADIUS = 0.030
# Place the virtual surface inside the physical sphere to build a grip force.
TARGET_RADIUS = RADIUS - 0.003
JOINT_LIMIT_MARGIN = 0.01  # Activation margin in radians, separate from the hard joint range.
VMC_JOINTS = ("thumb_roll", "thumb_abad", "thumb_mcp", "thumb_pip",
              "index_abad", "index_mcp", "index_pip", "middle_abad", "middle_mcp",
              "middle_pip", "ring_mcp", "pinky_mcp")
CLOSURE_RAMP_TIME = 4.0  # Seconds; the simulation starts with every joint at zero.
# Additional virtual torsional springs for O12 thumb opposition. These are
# equilibrium angles of force elements, NOT initial positions or a joint path.
# They adapt the grasp to this hand; they are not parameters from the paper.
OPPOSITION_REST = np.array([0.73, -0.55])  # Roll and ab/adduction, radians.
OPPOSITION_STIFFNESS = 0.4  # N m/rad; joint damping remains that of the MJCF.
# Points on the palmar faces of the O12 collision meshes, at local y = 0.
# Each triplet is in its own link frame, ordered from distal to proximal.
PHALANX_POINTS = {
    "thumb": ((0.007662, 0, 0.020), (0.010565, 0, 0.019), (0.022434, 0, 0.034)),
    "index": ((-0.000114, 0, 0.015), (0.011215, 0, 0.018), (0.009002, 0, 0.025)),
    "middle": ((-0.000114, 0, 0.015), (0.010970, 0, 0.018), (0.009833, 0, 0.025)),
    "ring": ((-0.001243, 0, 0.017), (0.011414, 0, 0.018), (0.009284, 0, 0.025)),
    "pinky": ((-0.001243, 0, 0.017), (0.011414, 0, 0.018), (0.009284, 0, 0.025)),
}


def add_template(spec):
    """Create the fixed control reference and show the force application points."""
    spec.body("R_palm").add_site(
        name=TEMPLATE_NAME, type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=PALM_CENTER,
        size=[TARGET_RADIUS, 0, 0], rgba=[0.65, 0.2, 0.7, 0],
    )
    for finger in FINGERS:
        for phalanx, point in zip(PHALANGES, PHALANX_POINTS[finger]):
            spec.body(f"R_{finger}_{phalanx}_link").add_site(
                name=f"power_{finger}_{phalanx}", pos=point, size=[0.002, 0, 0],
                rgba=[1, 0.6, 0.15, 1],
            )


class PowerSphere:
    """Accumulate generalized forces from a fixed compliant template."""

    # Base distribution: alpha = 1, beta = 0.1, per Eq. (5). The additional
    # thumb multiplier below adapts it to O12; this is not the paper's alpha=1 trial.
    _PULL_STIFFNESS = 85.0 * 0.1 ** (np.arange(len(PHALANGES)) / (len(PHALANGES) - 1))
    _THUMB_PULL_SCALE = 4.0
    _THUMB_PLANE_STIFFNESS = 150.0  # N/m, acting on distance to the flexion plane.
    _SURFACE_STIFFNESS = 2500.0
    _SURFACE_DAMPING = 25.0
    _DAMPING_DECAY = -0.01 / np.log(0.2)
    _SPACING_STIFFNESS = 0.002

    def __init__(self, model):
        self.template_id = model.site(TEMPLATE_NAME).id
        self.site_ids = np.array([
            [model.site(f"power_{finger}_{phalanx}").id for phalanx in PHALANGES]
            for finger in FINGERS
        ])
        self.jacobian = np.empty((3, model.nv))
        self.angular_jacobian = np.empty((3, model.nv))
        opposition_joints = [model.joint(f"R_thumb_{name}_joint").id for name in ("roll", "abad")]
        self.opposition_qpos = model.jnt_qposadr[opposition_joints]
        self.opposition_dofs = model.jnt_dofadr[opposition_joints]
        self.couplings = []
        for eid in range(model.neq):
            if model.eq_type[eid] == mujoco.mjtEq.mjEQ_JOINT:
                child, parent = model.eq_obj1id[eid], model.eq_obj2id[eid]
                poly = model.eq_data[eid, :5].copy()
                self.couplings.append((child, parent, poly, np.polynomial.polynomial.polyder(poly)))

    def reset(self, model, data):
        # Start on the manufacturer's joint coupling curves.
        for child, parent, poly, _ in self.couplings:
            child_pos, parent_pos = model.jnt_qposadr[[child, parent]]
            offset = data.qpos[parent_pos] - model.qpos0[parent_pos]
            data.qpos[child_pos] = model.qpos0[child_pos] + np.polynomial.polynomial.polyval(offset, poly)
        mujoco.mj_forward(model, data)
        _, normals = self._geometry(data)
        self.rest_angles = np.arccos(self._neighbor_cosines(normals[1:, 0]))

    def _geometry(self, data):
        radial = data.site_xpos[self.site_ids] - data.site_xpos[self.template_id]
        distances = np.linalg.norm(radial, axis=2)
        normals = radial / np.maximum(distances[..., None], 1e-12)
        return distances, normals

    @staticmethod
    def _neighbor_cosines(normals):
        return np.clip(np.sum(normals[:-1] * normals[1:], axis=1), -1, 1)

    def apply(self, model, data):
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        distances, normals = self._geometry(data)
        gaps = distances - TARGET_RADIUS
        # Each terminal slides to center + TARGET_RADIUS * normal. Its spring uses
        # the gap to that projection. The template adds unilateral repulsion.
        # Increase attraction smoothly while the thumb base rotates into
        # opposition. All motion is produced by torque from the open hand.
        progress = np.clip(data.time / CLOSURE_RAMP_TIME, 0.0, 1.0)
        attraction_scale = progress**2 * (3.0 - 2.0 * progress)
        pull = -attraction_scale * self._PULL_STIFFNESS * gaps
        pull[0] *= self._THUMB_PULL_SCALE
        repulsion = self._SURFACE_STIFFNESS * np.maximum(-gaps, 0)
        damping = 3.0 + 5.0 * np.exp(-np.abs(gaps) / self._DAMPING_DECAY)
        damping += self._SURFACE_DAMPING * np.maximum(1 - distances / (1.05 * TARGET_RADIUS), 0)

        forces = (pull + repulsion)[..., None] * normals
        # Angular springs between adjacent long fingers limit bunching.
        tips = normals[1:, 0]
        cosines = self._neighbor_cosines(tips)
        angles = np.arccos(cosines)
        sine = np.maximum(np.sin(angles), 1e-8)
        scale = self._SPACING_STIFFNESS * (angles - self.rest_angles) / sine
        tip_distances = np.maximum(distances[1:, 0], 1e-12)
        directions_left = tips[1:] - cosines[:, None] * tips[:-1]
        directions_right = tips[:-1] - cosines[:, None] * tips[1:]
        forces[1:-1, 0] += (scale / tip_distances[:-1])[:, None] * directions_left
        forces[2:, 0] += (scale / tip_distances[1:])[:, None] * directions_right

        for i, j in np.ndindex(self.site_ids.shape):
            mujoco.mj_jacSite(model, data, self.jacobian, None, self.site_ids[i, j])
            radial_speed = normals[i, j] @ (self.jacobian @ data.qvel)
            force = forces[i, j] - damping[i, j] * radial_speed * normals[i, j]
            data.qfrc_applied[:] += self.jacobian.T @ force

        # tau = -dU/dq for U = 1/2 k (q - q_rest)^2. These two base joints
        # were previously held by position servos, preventing opposition.
        data.qfrc_applied[self.opposition_dofs] += OPPOSITION_STIFFNESS * (
            OPPOSITION_REST - data.qpos[self.opposition_qpos]
        )

        # The thumb's local Y axis is normal to its flexion plane. Guide that
        # plane toward the sphere center so that the inner faces, rather than
        # the lateral edges, take the load. For e = a dot (center - point),
        # U = 1/2 k e^2 gives a force k e a and a moment -k e (a cross delta).
        # Both contributions are needed because the plane also rotates.
        plane_site = self.site_ids[0, 2]
        plane_body = model.site_bodyid[plane_site]
        plane_normal = data.xmat[plane_body].reshape(3, 3)[:, 1]
        delta = data.site_xpos[self.template_id] - data.site_xpos[plane_site]
        plane_error = plane_normal @ delta
        plane_force = self._THUMB_PLANE_STIFFNESS * plane_error * plane_normal
        plane_moment = -self._THUMB_PLANE_STIFFNESS * plane_error * np.cross(plane_normal, delta)
        mujoco.mj_jacSite(model, data, self.jacobian, self.angular_jacobian, plane_site)
        data.qfrc_applied[:] += self.jacobian.T @ plane_force + self.angular_jacobian.T @ plane_moment

        # A passive joint driven by q_child = f(q_parent) contributes through f'.
        for child, parent, _, derivative in self.couplings:
            child_dof, parent_dof = model.jnt_dofadr[[child, parent]]
            parent_pos = model.jnt_qposadr[parent]
            offset = data.qpos[parent_pos] - model.qpos0[parent_pos]
            ratio = np.polynomial.polynomial.polyval(offset, derivative)
            data.qfrc_applied[parent_dof] += ratio * data.qfrc_applied[child_dof]

    def report(self, data, label):
        distances, _ = self._geometry(data)
        gaps_mm = (distances - TARGET_RADIUS) * 1000
        print(f"{label} at t={data.time:.3f} s. Gap to fixed VMC template [mm] (negative: inside)")
        print("           distal    middle  proximal")
        for finger, gaps in zip(FINGERS, gaps_mm):
            print(f"  {finger:6s} " + " ".join(f"{gap:9.2f}" for gap in gaps))
