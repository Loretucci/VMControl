import numpy as np
from .base import VMCComponent
from ..core.state import ObjectState


class LinearDamper(VMCComponent):
    r"""Linear virtual velocity damper.

    .. math::
        \boldsymbol{F} = D (\boldsymbol{v}_{\text{target}} - \boldsymbol{v})
    """

    def __init__(self, damping: np.ndarray | float):
        super().__init__()
        if np.isscalar(damping):
            self.D = np.diag([float(damping)] * 3)
        elif damping.ndim == 1:
            self.D = np.diag(damping.astype(float))
        else:
            self.D = np.asarray(damping, dtype=float)

    def compute_force(
        self, source: ObjectState, target: ObjectState
    ) -> np.ndarray:
        source_velocity = source.linear_velocity if source.linear_velocity is not None else np.zeros(3)
        target_velocity = target.linear_velocity if target.linear_velocity is not None else np.zeros(3)
        return self.D @ (target_velocity - source_velocity)

    @property
    def requires_velocity(self) -> bool:
        return True

    def update(self, **parameters: object) -> None:
        if "damping" in parameters:
            damping = np.asarray(parameters.pop("damping"), dtype=float)
            self.D = np.eye(3) * float(damping) if damping.ndim == 0 else (
                np.diag(damping) if damping.ndim == 1 else damping
            )
        super().update(**parameters)


class TanhDamper(VMCComponent):
    r"""Smoothly saturating virtual damper using hyperbolic tangent.

    .. math::
        \boldsymbol{F} = F_{d,\max} \tanh\left(\frac{D \boldsymbol{e}_v}{F_{d,\max}}\right)
    """

    def __init__(
        self, damping: np.ndarray | float, max_damping_force: np.ndarray | float
    ):
        super().__init__()
        if np.isscalar(damping):
            self.D = np.diag([float(damping)] * 3)
        elif damping.ndim == 1:
            self.D = np.diag(damping.astype(float))
        else:
            self.D = np.asarray(damping, dtype=float)

        self.F_max = (
            np.full(3, float(max_damping_force))
            if np.isscalar(max_damping_force)
            else np.asarray(max_damping_force, dtype=float)
        )

    def compute_force(
        self, source: ObjectState, target: ObjectState
    ) -> np.ndarray:
        source_velocity = source.linear_velocity if source.linear_velocity is not None else np.zeros(3)
        target_velocity = target.linear_velocity if target.linear_velocity is not None else np.zeros(3)
        lin_force = self.D @ (target_velocity - source_velocity)
        denom = np.maximum(self.F_max, 1e-6)
        return self.F_max * np.tanh(lin_force / denom)

    @property
    def requires_velocity(self) -> bool:
        return True

    def update(self, **parameters: object) -> None:
        if "damping" in parameters:
            damping = np.asarray(parameters.pop("damping"), dtype=float)
            self.D = np.eye(3) * float(damping) if damping.ndim == 0 else (
                np.diag(damping) if damping.ndim == 1 else damping
            )
        if "max_damping_force" in parameters:
            max_force = np.asarray(parameters.pop("max_damping_force"), dtype=float)
            self.F_max = np.full(3, float(max_force)) if max_force.ndim == 0 else max_force
        super().update(**parameters)


class RotationalDamper(VMCComponent):
    r"""Linear virtual rotational velocity damper.

    .. math::
        \boldsymbol{\tau} = D_r (\boldsymbol{\omega}_{\text{target}} - \boldsymbol{\omega}_{\text{source}})
    """

    is_rotational = True

    def __init__(self, damping: np.ndarray | float):
        super().__init__()
        if np.isscalar(damping):
            self.D = np.diag([float(damping)] * 3)
        elif damping.ndim == 1:
            self.D = np.diag(damping.astype(float))
        else:
            self.D = np.asarray(damping, dtype=float)

    @property
    def requires_velocity(self) -> bool:
        return True

    def compute_force(
        self, source: ObjectState, target: ObjectState
    ) -> np.ndarray:
        w_source = source.angular_velocity if source.angular_velocity is not None else np.zeros(3)
        w_target = target.angular_velocity if target.angular_velocity is not None else np.zeros(3)
        return self.D @ (w_target - w_source)

    def update(self, **parameters: object) -> None:
        if "damping" in parameters:
            damping = np.asarray(parameters.pop("damping"), dtype=float)
            self.D = np.eye(3) * float(damping) if damping.ndim == 0 else (
                np.diag(damping) if damping.ndim == 1 else damping
            )
        super().update(**parameters)


class RotationalTanhDamper(VMCComponent):
    r"""Smoothly saturating virtual rotational damper using hyperbolic tangent.

    .. math::
        \boldsymbol{\tau} = \tau_{d,\max} \tanh\left(\frac{D_r \boldsymbol{e}_\omega}{\tau_{d,\max}}\right)
    """

    is_rotational = True

    def __init__(
        self, damping: np.ndarray | float, max_torque: np.ndarray | float
    ):
        super().__init__()
        if np.isscalar(damping):
            self.D = np.diag([float(damping)] * 3)
        elif damping.ndim == 1:
            self.D = np.diag(damping.astype(float))
        else:
            self.D = np.asarray(damping, dtype=float)

        self.tau_max = (
            np.full(3, float(max_torque))
            if np.isscalar(max_torque)
            else np.asarray(max_torque, dtype=float)
        )

    @property
    def requires_velocity(self) -> bool:
        return True

    def compute_force(
        self, source: ObjectState, target: ObjectState
    ) -> np.ndarray:
        w_source = source.angular_velocity if source.angular_velocity is not None else np.zeros(3)
        w_target = target.angular_velocity if target.angular_velocity is not None else np.zeros(3)
        lin_torque = self.D @ (w_target - w_source)
        denom = np.maximum(self.tau_max, 1e-6)
        return self.tau_max * np.tanh(lin_torque / denom)

    def update(self, **parameters: object) -> None:
        if "damping" in parameters:
            damping = np.asarray(parameters.pop("damping"), dtype=float)
            self.D = np.eye(3) * float(damping) if damping.ndim == 0 else (
                np.diag(damping) if damping.ndim == 1 else damping
            )
        if "max_torque" in parameters:
            mt = np.asarray(parameters.pop("max_torque"), dtype=float)
            self.tau_max = np.full(3, float(mt)) if mt.ndim == 0 else mt
        super().update(**parameters)