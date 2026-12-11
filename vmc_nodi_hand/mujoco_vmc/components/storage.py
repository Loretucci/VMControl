import numpy as np
from .base import VMCComponent
from ..core.state import ObjectState


class LinearSpring(VMCComponent):
    r"""Linear virtual translational spring.

    .. math::
        \boldsymbol{F} = K (\boldsymbol{x}_{\text{target}} - \boldsymbol{x})
    """

    def __init__(self, stiffness: np.ndarray | float):
        super().__init__()
        if np.isscalar(stiffness):
            self.K = np.diag([float(stiffness)] * 3)
        elif stiffness.ndim == 1:
            self.K = np.diag(stiffness.astype(float))
        else:
            self.K = np.asarray(stiffness, dtype=float)

    def compute_force(
        self, source: ObjectState, target: ObjectState
    ) -> np.ndarray:
        return self.K @ (target.position - source.position)

    def update(self, **parameters: object) -> None:
        if "stiffness" in parameters:
            stiffness = np.asarray(parameters.pop("stiffness"), dtype=float)
            self.K = np.eye(3) * float(stiffness) if stiffness.ndim == 0 else (
                np.diag(stiffness) if stiffness.ndim == 1 else stiffness
            )
        super().update(**parameters)


class TanhSpring(VMCComponent):
    r"""Smoothly saturating virtual spring using hyperbolic tangent.

    .. math::
        \boldsymbol{F} = F_{\max} \tanh\left(\frac{K \boldsymbol{e}}{F_{\max}}\right)
    """

    def __init__(
        self, stiffness: np.ndarray | float, max_force: np.ndarray | float
    ):
        super().__init__()
        if np.isscalar(stiffness):
            self.K = np.diag([float(stiffness)] * 3)
        elif stiffness.ndim == 1:
            self.K = np.diag(stiffness.astype(float))
        else:
            self.K = np.asarray(stiffness, dtype=float)

        self.F_max = (
            np.full(3, float(max_force))
            if np.isscalar(max_force)
            else np.asarray(max_force, dtype=float)
        )

    def compute_force(
        self, source: ObjectState, target: ObjectState
    ) -> np.ndarray:
        lin_force = self.K @ (target.position - source.position)
        denom = np.maximum(self.F_max, 1e-6)
        return self.F_max * np.tanh(lin_force / denom)

    def update(self, **parameters: object) -> None:
        if "stiffness" in parameters:
            stiffness = np.asarray(parameters.pop("stiffness"), dtype=float)
            self.K = np.eye(3) * float(stiffness) if stiffness.ndim == 0 else (
                np.diag(stiffness) if stiffness.ndim == 1 else stiffness
            )
        if "max_force" in parameters:
            max_force = np.asarray(parameters.pop("max_force"), dtype=float)
            self.F_max = np.full(3, float(max_force)) if max_force.ndim == 0 else max_force
        super().update(**parameters)


class ReLUSpring(VMCComponent):
    r"""One-sided or threshold-activated virtual spring using a Rectified Linear Unit (ReLU).

    The spring remains inactive while the displacement or penetration is below ``threshold``.
    Once exceeded, the restoring force ramps with ``stiffness``, optionally saturating at ``max_force``.

    .. math::
        \delta = \max(0, \|\boldsymbol{e}\| - d_{\text{threshold}}) \\
        \boldsymbol{F} = \min(F_{\max}, K \delta) \frac{\boldsymbol{e}}{\|\boldsymbol{e}\|}
    """

    def __init__(
        self,
        stiffness: np.ndarray | float,
        threshold: float = 0.0,
        max_force: float | np.ndarray | None = None,
    ):
        super().__init__()
        if np.isscalar(stiffness):
            self.K = np.diag([float(stiffness)] * 3)
            self.k_scalar = float(stiffness)
        elif stiffness.ndim == 1:
            self.K = np.diag(stiffness.astype(float))
            self.k_scalar = float(stiffness[0])
        else:
            self.K = np.asarray(stiffness, dtype=float)
            self.k_scalar = float(np.mean(np.diag(self.K)))

        self.threshold = float(threshold)
        self.max_force = float(max_force) if (max_force is not None and np.isscalar(max_force)) else None

    def compute_force(
        self, source: ObjectState, target: ObjectState
    ) -> np.ndarray:
        e = target.position - source.position
        r = float(np.linalg.norm(e))
        if r <= self.threshold or r < 1e-9:
            return np.zeros(3)
        penetration = r - self.threshold
        f_mag = self.k_scalar * penetration
        if self.max_force is not None:
            f_mag = min(f_mag, self.max_force)
        return f_mag * (e / r)

    def compute_scalar_force(self, penetration: float) -> float:
        """Computes 1D restoring force for joint barriers or scalar displacements.

        Args:
            penetration: Penetration depth beyond the activation boundary (delta >= 0).
        """
        if penetration <= self.threshold:
            return 0.0
        delta = penetration - self.threshold
        f = self.k_scalar * delta
        if self.max_force is not None:
            f = min(f, self.max_force)
        return float(f)

    def update(self, **parameters: object) -> None:
        if "stiffness" in parameters:
            stiffness = np.asarray(parameters.pop("stiffness"), dtype=float)
            if stiffness.ndim == 0:
                self.K = np.eye(3) * float(stiffness)
                self.k_scalar = float(stiffness)
            elif stiffness.ndim == 1:
                self.K = np.diag(stiffness)
                self.k_scalar = float(stiffness[0])
            else:
                self.K = stiffness
                self.k_scalar = float(np.mean(np.diag(stiffness)))
        if "threshold" in parameters:
            self.threshold = float(parameters.pop("threshold"))
        if "max_force" in parameters:
            mf = parameters.pop("max_force")
            self.max_force = float(mf) if mf is not None else None
        super().update(**parameters)


class GaussianSpring(VMCComponent):
    r"""Locally active virtual spring whose potential energy is a Gaussian well.

    The restoring force is the derivative of the Gaussian energy potential:

    .. math::
        U(\boldsymbol{e}) = -U_0 \exp\left(-\frac{\|\boldsymbol{e}\|^2}{2\sigma^2}\right) \\
        \boldsymbol{F}(\boldsymbol{e}) = -\nabla U(\boldsymbol{e}) = K \boldsymbol{e} \exp\left(-\frac{\|\boldsymbol{e}\|^2}{2\sigma^2}\right)

    The force behaves like a linear spring near the equilibrium center (:math:`\|\boldsymbol{e}\| \ll \sigma`),
    attains a peak restoring force at :math:`\|\boldsymbol{e}\| = \sigma`, and smoothly decays to zero
    outside the local basin of influence (:math:`\|\boldsymbol{e}\| \gg \sigma`).
    """

    def __init__(
        self,
        stiffness: np.ndarray | float,
        sigma: float = 0.05,
        peak_force: float | None = None,
    ):
        super().__init__()
        self.sigma = float(max(sigma, 1e-6))

        if peak_force is not None:
            # F_peak = k * sigma * exp(-0.5) => k = F_peak / (sigma * exp(-0.5))
            stiffness = float(peak_force) / (self.sigma * np.exp(-0.5))

        if np.isscalar(stiffness):
            self.K = np.diag([float(stiffness)] * 3)
            self.k_scalar = float(stiffness)
        elif stiffness.ndim == 1:
            self.K = np.diag(stiffness.astype(float))
            self.k_scalar = float(stiffness[0])
        else:
            self.K = np.asarray(stiffness, dtype=float)
            self.k_scalar = float(np.mean(np.diag(self.K)))

    def compute_force(
        self, source: ObjectState, target: ObjectState
    ) -> np.ndarray:
        e = target.position - source.position
        r_sq = float(np.sum(e**2))
        decay = float(np.exp(-r_sq / (2.0 * (self.sigma**2))))
        return (self.K @ e) * decay

    def compute_scalar_force(self, delta: float) -> float:
        """Computes 1D restoring force for joint or scalar displacement."""
        decay = float(np.exp(-(delta**2) / (2.0 * (self.sigma**2))))
        return float(self.k_scalar * delta * decay)

    def potential_energy(self, delta: float | np.ndarray) -> float:
        """Returns the potential energy at given displacement."""
        r_sq = float(np.sum(np.asarray(delta, dtype=float) ** 2))
        # U_0 = k * sigma^2
        u0 = self.k_scalar * (self.sigma**2)
        return float(-u0 * np.exp(-r_sq / (2.0 * (self.sigma**2))))

    def update(self, **parameters: object) -> None:
        if "stiffness" in parameters:
            stiffness = np.asarray(parameters.pop("stiffness"), dtype=float)
            if stiffness.ndim == 0:
                self.K = np.eye(3) * float(stiffness)
                self.k_scalar = float(stiffness)
            elif stiffness.ndim == 1:
                self.K = np.diag(stiffness)
                self.k_scalar = float(stiffness[0])
            else:
                self.K = stiffness
                self.k_scalar = float(np.mean(np.diag(stiffness)))
        if "sigma" in parameters:
            self.sigma = float(max(float(parameters.pop("sigma")), 1e-6))
        super().update(**parameters)


def rotation_matrix_to_axis_angle(R: np.ndarray) -> np.ndarray:
    """Computes axis-angle error vector theta * u = Log(R) in so(3) from a 3x3 rotation matrix."""
    tr = float(np.trace(R))
    cos_theta = np.clip((tr - 1.0) / 2.0, -1.0, 1.0)
    theta = float(np.arccos(cos_theta))

    if theta < 1e-5:
        v = np.array([
            R[2, 1] - R[1, 2],
            R[0, 2] - R[2, 0],
            R[1, 0] - R[0, 1],
        ], dtype=float)
        return 0.5 * v
    elif theta < np.pi - 1e-3:
        v = np.array([
            R[2, 1] - R[1, 2],
            R[0, 2] - R[2, 0],
            R[1, 0] - R[0, 1],
        ], dtype=float)
        return (theta / (2.0 * np.sin(theta))) * v
    else:
        diag = np.diag(R)
        i = int(np.argmax(diag))
        u = np.zeros(3)
        u[i] = np.sqrt(max(0.0, (R[i, i] + 1.0) / 2.0))
        if u[i] > 1e-6:
            for j in range(3):
                if j != i:
                    u[j] = (R[i, j] + R[j, i]) / (4.0 * u[i])
        norm = float(np.linalg.norm(u))
        if norm > 1e-6:
            u /= norm
        return theta * u


class RotationalSpring(VMCComponent):
    r"""Linear virtual rotational spring based on the SO(3) logarithmic map.

    .. math::
        R_{\text{err}} = R_{\text{target}} R_{\text{source}}^T \\
        \boldsymbol{e}_R = \text{Log}(R_{\text{err}}) = \theta \boldsymbol{u} \\
        \boldsymbol{\tau} = K_r \boldsymbol{e}_R
    """

    is_rotational = True

    def __init__(self, stiffness: np.ndarray | float):
        super().__init__()
        if np.isscalar(stiffness):
            self.K = np.diag([float(stiffness)] * 3)
        elif stiffness.ndim == 1:
            self.K = np.diag(stiffness.astype(float))
        else:
            self.K = np.asarray(stiffness, dtype=float)

    def compute_force(
        self, source: ObjectState, target: ObjectState
    ) -> np.ndarray:
        r_err = target.rotation @ source.rotation.T
        e_rot = rotation_matrix_to_axis_angle(r_err)
        return self.K @ e_rot

    def update(self, **parameters: object) -> None:
        if "stiffness" in parameters:
            stiffness = np.asarray(parameters.pop("stiffness"), dtype=float)
            self.K = np.eye(3) * float(stiffness) if stiffness.ndim == 0 else (
                np.diag(stiffness) if stiffness.ndim == 1 else stiffness
            )
        super().update(**parameters)


class RotationalTanhSpring(VMCComponent):
    r"""Smoothly saturating virtual rotational spring using hyperbolic tangent on SO(3).

    .. math::
        R_{\text{err}} = R_{\text{target}} R_{\text{source}}^T \\
        \boldsymbol{e}_R = \text{Log}(R_{\text{err}}) = \theta \boldsymbol{u} \\
        \boldsymbol{\tau} = \tau_{\max} \tanh\left(\frac{K_r \boldsymbol{e}_R}{\tau_{\max}}\right)
    """

    is_rotational = True

    def __init__(
        self, stiffness: np.ndarray | float, max_torque: np.ndarray | float
    ):
        super().__init__()
        if np.isscalar(stiffness):
            self.K = np.diag([float(stiffness)] * 3)
        elif stiffness.ndim == 1:
            self.K = np.diag(stiffness.astype(float))
        else:
            self.K = np.asarray(stiffness, dtype=float)

        self.tau_max = (
            np.full(3, float(max_torque))
            if np.isscalar(max_torque)
            else np.asarray(max_torque, dtype=float)
        )

    def compute_force(
        self, source: ObjectState, target: ObjectState
    ) -> np.ndarray:
        r_err = target.rotation @ source.rotation.T
        e_rot = rotation_matrix_to_axis_angle(r_err)
        lin_torque = self.K @ e_rot
        denom = np.maximum(self.tau_max, 1e-6)
        return self.tau_max * np.tanh(lin_torque / denom)

    def update(self, **parameters: object) -> None:
        if "stiffness" in parameters:
            stiffness = np.asarray(parameters.pop("stiffness"), dtype=float)
            self.K = np.eye(3) * float(stiffness) if stiffness.ndim == 0 else (
                np.diag(stiffness) if stiffness.ndim == 1 else stiffness
            )
        if "max_torque" in parameters:
            mt = np.asarray(parameters.pop("max_torque"), dtype=float)
            self.tau_max = np.full(3, float(mt)) if mt.ndim == 0 else mt
        super().update(**parameters)