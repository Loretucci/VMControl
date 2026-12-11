#!/usr/bin/env python3
"""[NEW 16/11/2026] Repulsive virtual components for H5 (not part of Omar's library).

All of them follow the interface of mujoco_vmc components: compute_force(source, target) returns the force
applied to the SOURCE point (the robot site). They are used inside a VirtualConnection like any spring.

  PlaneRepulsion  : one-sided spring that pushes a point away from a plane (table, elbow height).
  FunnelRepulsion : a "floor" at carry height with a steep-walled hole above the goal (vertical guide made of repulsion).
  camera_repulsion: helper, Omar's GaussianSpring with NEGATIVE stiffness (repulsive bump around a point).

`offset` (PlaneRepulsion, FunnelRepulsion): the distance is evaluated at source.position + offset, while the force is
still applied to the source site. H5 uses it to evaluate the fields at the FINGERTIPS (which move with the opening)
and apply the force to the TCP site of fr3_link7.
"""

import numpy as np

from mujoco_vmc import GaussianSpring, VMCComponent


def _saturated(stiffness, depth, max_force):
    """Smooth saturation, same shape as TanhSpring: 0 at depth = 0, -> max_force for large depth."""
    return max_force * np.tanh(stiffness * depth / max_force)


class PlaneRepulsion(VMCComponent):
    """One-sided repulsion from a plane.

    The plane passes through target.position, with unit normal `normal` (pointing to the free side).
    d = normal . (p - p0) is the signed distance of the point from the plane (its perpendicular projection):
      d >= d0 : no force
      d <  d0 : F = max_force * tanh(k (d0 - d) / max_force) along the normal (also below the plane)
    Only the velocity along the normal is DAMPED, and only inside the active zone.
    The force has no component parallel to the plane: the point slides freely over it.
    """

    def __init__(self, normal, stiffness, d0, max_force, damping=0.0):
        super().__init__()
        self.normal = np.asarray(normal, dtype=float) / np.linalg.norm(normal)
        self.stiffness = float(stiffness)
        self.d0 = float(d0)
        self.max_force = float(max_force)
        self.damping = float(damping)
        self.offset = np.zeros(3)
        self.last_distance = np.inf      # for the status print

    def compute_force(self, source, target):
        d = float(self.normal @ (source.position + self.offset - target.position))
        self.last_distance = d
        if d >= self.d0:
            return np.zeros(3)
        f = _saturated(self.stiffness, self.d0 - d, self.max_force)
        if self.damping > 0.0 and source.linear_velocity is not None:
            f -= self.damping * float(self.normal @ source.linear_velocity)
        # [NEW 17/11/2026] TO DISCUSS (damping of the repulsive fields, same in FunnelRepulsion):
        #  a) leaving the zone fast (v_n > 0) the damper can make f < 0: the field PULLS towards the plane
        #     e.g. lifting from the table at 0.1 m/s with damping 20 -> about 2 N downwards in the last mm.
        #  b) entering the zone (d = d0) the spring part is 0 but the damper gives D*|v| at once: a step of force
        #     on the border (2 N at 0.1 m/s).
        #  Possible fix (Hunt-Crossley-like contact): damping grows with the penetration, and no pulling force:
        #     depth = self.d0 - d
        #     f = _saturated(k, depth, Fmax) - self.damping * min(1.0, depth / self.d0) * v_n
        #     f = max(f, 0.0)
        return f * self.normal


class FunnelRepulsion(VMCComponent):
    """Repulsive floor with a hole above the goal: the approach "from above" as a field, not as a trajectory.

    Vertical axis through target.position (the goal of the fingertips). With rho = horizontal distance from the axis,
    the surface is

        z_s(rho) = min( z_cap,  z_goal + slope * max(0, rho - rho0) )

      rho <  rho0            : free column, floor at the goal height
      rho0 < rho < rho_cap   : steep wall (it pushes mostly TOWARDS the axis, a little up)
      beyond                 : flat floor at z_cap (carry height): far from the goal the hand stays high

    phi = z - z_s(rho) is the height of the point above the surface. Below it (phi < 0):
        F = max_force * tanh(k (-phi) / max_force) * n,     n = grad(phi) / |grad(phi)|
    so the force is normal to the surface. Nothing depends on time: it is a function of the measured position only.
    Optional damping along n (same as PlaneRepulsion), only below the surface; H5 uses --field-damping.
    If the goal is higher than z_cap the surface is just the flat floor at z_cap.
    """

    def __init__(self, z_cap, rho0, slope, stiffness, max_force, damping=0.0):
        super().__init__()
        self.z_cap = float(z_cap)
        self.rho0 = float(rho0)
        self.slope = float(slope)
        self.stiffness = float(stiffness)
        self.max_force = float(max_force)
        self.damping = float(damping)
        self.offset = np.zeros(3)
        self.last_phi = np.inf           # for the status print

    def surface(self, rho, z_goal):
        """Height of the surface at distance rho from the axis, and its radial slope there."""
        z_wall = z_goal + self.slope * max(0.0, rho - self.rho0)
        if z_wall >= self.z_cap or z_goal >= self.z_cap:
            return self.z_cap, 0.0                       # flat floor
        return z_wall, (self.slope if rho > self.rho0 else 0.0)

    def compute_force(self, source, target):
        
        p = source.position + self.offset           # P: point where the field is evaluated (fingertips in H5)
        g = target.position                         # G: goal; the funnel axis is the vertical line through G

        # step 1: horizontal distance of P from the axis
        r_xy = p[:2] - g[:2]                        # horizontal vector axis -> P
        rho = float(np.linalg.norm(r_xy))           # rho = |(x, y) - (x_g, y_g)|

        # step 2: surface height under P and its radial slope
        z_s, dzs_drho = self.surface(rho, float(g[2]))   # dzs_drho = z_s'(rho): slope on the wall, 0 elsewhere

        # step 3: height of P above the surface
        phi = float(p[2] - z_s)                     # phi = z - z_s(rho)
        self.last_phi = phi
        if phi >= 0.0:                              # above the surface: no force
            return np.zeros(3)

        # steps 4-5: gradient of phi and unit normal of the surface
        #   dphi/dx = -z_s'(rho) * u_rho_x,   dphi/dy = -z_s'(rho) * u_rho_y,   dphi/dz = 1
        u_rho = r_xy / rho if rho > 1e-9 else np.zeros(2)   # horizontal unit vector axis -> P (0 on the axis)
        grad_phi = np.array([-dzs_drho * u_rho[0],  # dphi/dx
                             -dzs_drho * u_rho[1],  # dphi/dy
                             1.0])                  # dphi/dz
        n = grad_phi / np.linalg.norm(grad_phi)     # |grad_phi| = sqrt(1 + z_s'^2); floor: n = (0, 0, 1)

        # step 6: saturated spring on the depth -phi, plus damping of the velocity along n
        f = _saturated(self.stiffness, -phi, self.max_force)
        if self.damping > 0.0 and source.linear_velocity is not None:
            f -= self.damping * float(n @ source.linear_velocity)
        return f * n


def camera_repulsion(peak_force, sigma):
    """Repulsive bump around a point: Omar's GaussianSpring with negative stiffness.

    |F| = |K| r exp(-r^2 / 2 sigma^2): zero at the centre, peak `peak_force` at r = sigma, ~5% of the peak at 3 sigma.
    Choose sigma ~ size of the obstacle + margin, so the zone r < sigma (where the force decreases) is inside it.
    """
    stiffness = -float(peak_force) / (float(sigma) * np.exp(-0.5))
    return GaussianSpring(stiffness=stiffness, sigma=sigma)
