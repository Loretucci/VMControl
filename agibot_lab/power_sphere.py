"""Virtual connections for a free grasp around the AGIBOT test sphere."""

from dataclasses import dataclass

import mujoco
import numpy as np
from mujoco_vmc import (
    LinearDamper,
    LinearSpring,
    MuJoCoBody,
    MuJoCoSite,
    ObjectState,
    StaticObject,
    VirtualConnection,
    VirtualMechanism,
    VMCComponent,
)


# Experiment geometry and parameter sets
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
PHALANGES = ("dip", "pip", "mcp")
TEMPLATE_NAME = "power_sphere_template"
PALM_CENTER = (0.065, 0.0, 0.120)  # Upper grasp region in the R_palm frame.
RADIUS = 0.030
TEMPLATE_RADIUS = RADIUS - 0.003  # Inboard virtual barrier used by the reference trial.
INDEX_TIP = (FINGERS.index("index"), PHALANGES.index("dip"))
CLOSURE_RAMP_TIME = 4.0
JOINT_LIMIT_MARGIN = 0.01
OPPOSITION_REST = np.array([0.73, -0.55])  # Roll and ab/adduction in rad.
OPPOSITION_STIFFNESS = 0.4  # N m/rad.
THUMB_PULL_SCALE = 4.0
THUMB_PLANE_STIFFNESS = 150.0  # N/m.
SPACING_STIFFNESS = 0.002
TERMINAL_DRAG = 10.0  # N s/m for the massless sliding approximation.

# Points on the palmar faces of the O12 collision meshes, at local y = 0.
# Each triplet is in its own link frame, ordered from distal to proximal.
PHALANX_POINTS = {
    "thumb": ((0.007662, 0, 0.020), (0.010565, 0, 0.019), (0.022434, 0, 0.034)),
    "index": ((-0.000114, 0, 0.015), (0.011215, 0, 0.018), (0.009002, 0, 0.025)),
    "middle": ((-0.000114, 0, 0.015), (0.010970, 0, 0.018), (0.009833, 0, 0.025)),
    "ring": ((-0.001243, 0, 0.017), (0.011414, 0, 0.018), (0.009284, 0, 0.025)),
    "pinky": ((-0.001243, 0, 0.017), (0.011414, 0, 0.018), (0.009284, 0, 0.025)),
}



@dataclass(frozen=True)
class GraspGains:
    k0: float
    alpha: float
    beta: float
    c0: float
    c1: float
    d: float
    k_obj: float
    c_max: float

    def attraction_stiffness(self):
        """Equation (5), ordered from thumb and distal phalanx."""
        finger_exponent = np.linspace(0.0, 1.0, len(FINGERS))
        phalanx_exponent = np.linspace(0.0, 1.0, len(PHALANGES))
        return self.k0 * self.alpha ** finger_exponent[:, None] * self.beta ** phalanx_exponent

    def attraction_damping(self, extension):
        """Equation (6), with the exponential term at 20% when |z| = d."""
        decay_length = -self.d / np.log(0.2)
        return self.c0 + self.c1 * np.exp(-abs(extension) / decay_length)


GAINS = {
    # Keep the proven simulation tuning for regression and comparison.
    "baseline": GraspGains(k0=85.0, alpha=1.0, beta=0.1, c0=3.0, c1=5.0, d=0.01,
                           k_obj=2500.0, c_max=25.0),
    # Numerical values of Table I, Power sphere row, tested separately on the O12.
    "paper": GraspGains(k0=0.05, alpha=1.0, beta=0.1, c0=0.15, c1=0.2, d=0.01,
                        k_obj=5.0, c_max=5.0),
}


def add_grasp_sites(spec):
    """Attach the VMC sites to the palm and to the inside faces of the fingers."""
    spec.body("R_palm").add_site(
        name=TEMPLATE_NAME, type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=PALM_CENTER,
        size=[TEMPLATE_RADIUS, 0, 0], rgba=[0.65, 0.2, 0.7, 0],
    )
    for finger in FINGERS:
        for phalanx, point in zip(PHALANGES, PHALANX_POINTS[finger]):
            spec.body(f"R_{finger}_{phalanx}_link").add_site(
                name=f"power_{finger}_{phalanx}", pos=point, size=[0.002, 0, 0],
                rgba=[1, 0.6, 0.15, 1],
            )


def radial_geometry(position, center):
    radial = position - center
    distance = np.linalg.norm(radial)
    return distance, radial / max(distance, 1e-12)


def normal_damping(coefficient, normal):
    """Project a linear damper onto the current surface normal."""
    return coefficient * np.outer(normal, normal)


# Grasp-specific force laws used by Omar's VirtualConnection
class FingerSpacing(VMCComponent):
    """Force on one tip from the angular spring between two radial directions."""

    def __init__(self):
        super().__init__()
        self.center = np.zeros(3)
        self.rest_angle = 0.0

    def compute_force(self, source, target):
        distance, source_normal = radial_geometry(source.position, self.center)
        _, target_normal = radial_geometry(target.position, self.center)
        cosine = np.clip(source_normal @ target_normal, -1.0, 1.0)
        angle = np.arccos(cosine)
        sine = max(np.sin(angle), 1e-8)
        direction = target_normal - cosine * source_normal
        return SPACING_STIFFNESS * (angle - self.rest_angle) * direction / (sine * max(distance, 1e-12))


class ThumbPlaneAlignment(VMCComponent):
    """One contribution to the wrench from the thumb's flexion-plane error."""

    def __init__(self, rotational):
        super().__init__()
        self.is_rotational = rotational

    def compute_force(self, source, target):
        normal = source.rotation[:, 1]
        delta = target.position - source.position
        # Differentiate U = k/2 (normal dot delta)^2 with respect to translation
        # and rotation. VirtualConnection accumulates the two parts as a wrench.
        scale = THUMB_PLANE_STIFFNESS * (normal @ delta)
        if self.is_rotational:
            return -scale * np.cross(normal, delta)
        return scale * normal


# Sliding terminals and per-phalange connections
class SlidingTerminal:
    """A massless, stateful terminal in the frame of the physical sphere."""

    def reset(self, sphere, normal):
        self.local_normal = sphere.rotation.T @ normal
        self.peak_lag = 0.0
        self.peak_speed = 0.0
        self.peak_radius_error = 0.0

    def position(self, sphere):
        return sphere.position + RADIUS * (sphere.rotation @ self.local_normal)

    def update(self, sphere, finger_position, stiffness, timestep):
        normal = sphere.rotation @ self.local_normal
        offset = RADIUS * normal
        position = sphere.position + offset
        extension = finger_position - position
        reaction = stiffness * extension
        tangent_force = reaction - (reaction @ normal) * normal
        slip_velocity = tangent_force / TERMINAL_DRAG

        # The world velocity includes rigid transport by the sphere and slip
        # relative to it. Only the slip changes the stored sphere-frame direction.
        velocity = sphere.linear_velocity + np.cross(sphere.angular_velocity, offset) + slip_velocity
        self.local_normal += timestep / RADIUS * (sphere.rotation.T @ slip_velocity)
        self.local_normal /= np.linalg.norm(self.local_normal)
        _, projection_normal = radial_geometry(finger_position, sphere.position)
        self.peak_lag = max(self.peak_lag, np.linalg.norm(offset - RADIUS * projection_normal))
        self.peak_speed = max(self.peak_speed, np.linalg.norm(slip_velocity))
        self.peak_radius_error = max(self.peak_radius_error, abs(np.linalg.norm(offset) - RADIUS))
        return ObjectState(position, linear_velocity=velocity), normal, np.linalg.norm(extension)


class PhalanxConnection:
    """Attraction and virtual surface interaction for one inner phalanx site."""

    def __init__(self, site, stiffness, gains, sliding):
        self.site = site
        self.stiffness = stiffness
        self.gains = gains
        self.terminal = SlidingTerminal() if sliding else None
        self.attraction_target = StaticObject(ObjectState(np.zeros(3)))
        self.barrier_target = StaticObject(ObjectState(np.zeros(3)))
        self.spring = LinearSpring(0.0)
        self.damper = LinearDamper(0.0)
        self.surface_damper = LinearDamper(0.0)
        self.connections = (
            VirtualConnection(site, self.attraction_target, [self.spring, self.damper],
                              apply_to_target=False, name=f"{site.name}_attraction"),
            VirtualConnection(site, self.barrier_target, [LinearSpring(gains.k_obj), self.surface_damper],
                              apply_to_target=False, name=f"{site.name}_surface"),
        )

    def update(self, position, center, sphere, ramp, timestep):
        distance, normal = radial_geometry(position, center)
        gap = distance - TEMPLATE_RADIUS
        stiffness = ramp * self.stiffness
        self.spring.update(stiffness=stiffness)

        # A target on the virtual surface creates repulsion for penetration.
        # Outside, the spring has zero extension. Contact damping starts slightly earlier.
        barrier = position + max(-gap, 0.0) * normal
        self.barrier_target.set_state(ObjectState(barrier, linear_velocity=np.zeros(3)))
        surface_damping = self.gains.c_max * max(1.0 - distance / (1.05 * TEMPLATE_RADIUS), 0.0)
        self.surface_damper.update(damping=normal_damping(surface_damping, normal))

        if self.terminal is None:
            target = ObjectState(center + TEMPLATE_RADIUS * normal, linear_velocity=np.zeros(3))
            target_normal, extension = normal, gap
        else:
            target, target_normal, extension = self.terminal.update(sphere, position, stiffness, timestep)
        self.attraction_target.set_state(target)
        damping = self.gains.attraction_damping(extension)
        self.damper.update(damping=normal_damping(damping, target_normal))


class PowerSphere:
    """Update grasp geometry and apply all site forces through Omar's mechanism."""

    def __init__(self, model, gains, terminal_mode):
        self.template_id = model.site(TEMPLATE_NAME).id
        self.sphere = MuJoCoBody(model.body("sphere_body").id)
        self.center_target = StaticObject(ObjectState(np.zeros(3)))
        stiffness = gains.attraction_stiffness()
        stiffness[0] *= THUMB_PULL_SCALE
        self.phalanges = {}
        self.spacing = []
        connections = []
        for i, finger in enumerate(FINGERS):
            for j, phalanx in enumerate(PHALANGES):
                name = f"power_{finger}_{phalanx}"
                site = MuJoCoSite(model.site(name).id, name)
                sliding = terminal_mode == "sliding-all" or (
                    terminal_mode == "sliding-index" and (i, j) == INDEX_TIP
                )
                pair = PhalanxConnection(site, stiffness[i, j], gains, sliding)
                self.phalanges[i, j] = pair
                connections.extend(pair.connections)

        for i in range(1, len(FINGERS) - 1):
            left, right = (self.phalanges[index, 0].site for index in (i, i + 1))
            # The two derivatives of the angular potential give different
            # Cartesian directions. Evaluate each in its own one-way connection.
            forward, reverse = FingerSpacing(), FingerSpacing()
            self.spacing.append((left, right, forward, reverse))
            connections.append(VirtualConnection(left, right, [forward], apply_to_target=False))
            connections.append(VirtualConnection(right, left, [reverse], apply_to_target=False))

        thumb = self.phalanges[0, 2].site
        connections.append(
            VirtualConnection(
                thumb, self.center_target, [ThumbPlaneAlignment(False), ThumbPlaneAlignment(True)],
                apply_to_target=False, name="thumb_plane",
            )
        )
        self.mechanism = VirtualMechanism(connections)
        self.sliding_pairs = [pair for pair in self.phalanges.values() if pair.terminal is not None]

    def reset(self, model, data):
        """Initialize angular rest distances and the sliding state from the open hand."""
        center = data.site_xpos[self.template_id]
        for left, right, forward, reverse in self.spacing:
            _, left_normal = radial_geometry(data.site_xpos[left.site_id], center)
            _, right_normal = radial_geometry(data.site_xpos[right.site_id], center)
            rest_angle = np.arccos(np.clip(left_normal @ right_normal, -1.0, 1.0))
            forward.rest_angle = reverse.rest_angle = rest_angle
        if self.sliding_pairs:
            sphere = self.sphere.state(model, data)
            for pair in self.sliding_pairs:
                _, normal = radial_geometry(data.site_xpos[pair.site.site_id], sphere.position)
                pair.terminal.reset(sphere, normal)

    def apply(self, model, data):
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        center = data.site_xpos[self.template_id]
        self.center_target.set_state(ObjectState(center))
        sphere = self.sphere.state(model, data) if self.sliding_pairs else None
        progress = np.clip(data.time / CLOSURE_RAMP_TIME, 0.0, 1.0)
        ramp = progress**2 * (3.0 - 2.0 * progress)
        for pair in self.phalanges.values():
            pair.update(data.site_xpos[pair.site.site_id], center, sphere, ramp, model.opt.timestep)
        for _, _, forward, reverse in self.spacing:
            forward.center = reverse.center = center
        self.mechanism.apply(model, data)

    def report(self, data, label):
        center = data.site_xpos[self.template_id]
        print(f"{label} at t={data.time:.3f} s. Gap to the {1000 * TEMPLATE_RADIUS:g} mm virtual template [mm]")
        print("           distal    middle  proximal")
        for i, finger in enumerate(FINGERS):
            positions = np.stack([
                data.site_xpos[self.phalanges[i, j].site.site_id] for j in range(len(PHALANGES))
            ])
            gaps = 1000.0 * (np.linalg.norm(positions - center, axis=1) - TEMPLATE_RADIUS)
            print(f"  {finger:6s} " + " ".join(f"{gap:9.2f}" for gap in gaps))
        for pair in self.sliding_pairs:
            terminal = pair.terminal
            print(f"{pair.site.name}: peak lag to projection={1000 * terminal.peak_lag:.3f} mm, "
                  f"peak slip={1000 * terminal.peak_speed:.3f} mm/s, "
                  f"max radius error={terminal.peak_radius_error:.2e} m")

    def draw(self, model, data, scene):
        if not self.sliding_pairs:
            return
        sphere = self.sphere.state(model, data)
        scene.ngeom = 0
        for pair in self.sliding_pairs:
            _, normal = radial_geometry(data.site_xpos[pair.site.site_id], sphere.position)
            markers = (
                (pair.terminal.position(sphere), 0.0014, [0.1, 0.9, 1.0, 1.0]),
                (sphere.position + RADIUS * normal, 0.0008, [1.0, 1.0, 1.0, 1.0]),
            )
            for position, size, color in markers:
                mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                                   np.full(3, size), position, np.eye(3).ravel(), np.array(color))
                scene.ngeom += 1
