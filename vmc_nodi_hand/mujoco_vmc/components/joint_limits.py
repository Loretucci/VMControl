"""Joint limit barrier springs for Virtual Model Control."""

from __future__ import annotations

from typing import Sequence
import numpy as np
import mujoco

from .storage import ReLUSpring


class JointLimitSprings:
    """Manages virtual barrier springs around joint limits to prevent hard stops.

    For each joint with range [q_min, q_max] and tolerance epsilon:
    - Upper barrier activates when q > q_max - epsilon:
        penetration = q - (q_max - epsilon)
        tau = -ReLUSpring(penetration)
    - Lower barrier activates when q < q_min + epsilon:
        penetration = (q_min + epsilon) - q
        tau = +ReLUSpring(penetration)
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        tolerance: float | Sequence[float] = 0.08,
        max_torque: float | Sequence[float] | None = None,
        stiffness: float | Sequence[float] | None = None,
        damping: float | Sequence[float] = 0.0,
        joint_names: Sequence[str] | None = None,
    ) -> None:
        self.model = model
        self.joint_names: list[str] = []
        self.joint_ids: list[int] = []
        self.qpos_indices: list[int] = []
        self.dof_indices: list[int] = []
        self.limits: list[tuple[float, float]] = []
        self.tolerances: list[float] = []
        self.dampings: list[float] = []
        self.upper_springs: list[ReLUSpring] = []
        self.lower_springs: list[ReLUSpring] = []

        if joint_names is not None:
            candidate_names = list(joint_names)
        else:
            candidate_names = []
            for j_id in range(model.njnt):
                if model.jnt_limited[j_id]:
                    candidate_names.append(model.joint(j_id).name)

        n_joints = len(candidate_names)
        if n_joints == 0:
            return

        tol_array = np.full(n_joints, float(tolerance)) if np.isscalar(tolerance) else np.asarray(tolerance, dtype=float)
        damp_array = np.full(n_joints, float(damping)) if np.isscalar(damping) else np.asarray(damping, dtype=float)

        if max_torque is not None:
            max_tau_array = np.full(n_joints, float(max_torque)) if np.isscalar(max_torque) else np.asarray(max_torque, dtype=float)
        else:
            max_tau_array = np.full(n_joints, 60.0)

        if stiffness is not None:
            k_array = np.full(n_joints, float(stiffness)) if np.isscalar(stiffness) else np.asarray(stiffness, dtype=float)
        else:
            k_array = max_tau_array / np.maximum(tol_array, 1e-4)

        for idx, name in enumerate(candidate_names):
            j_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if j_id == -1:
                continue
            if not model.jnt_limited[j_id]:
                continue

            q_min, q_max = model.jnt_range[j_id]
            tol = float(tol_array[idx])
            k_val = float(k_array[idx])
            tau_max = float(max_tau_array[idx])
            d_val = float(damp_array[idx])

            self.joint_names.append(name)
            self.joint_ids.append(j_id)
            self.qpos_indices.append(int(model.jnt_qposadr[j_id]))
            self.dof_indices.append(int(model.jnt_dofadr[j_id]))
            self.limits.append((float(q_min), float(q_max)))
            self.tolerances.append(tol)
            self.dampings.append(d_val)

            self.upper_springs.append(ReLUSpring(stiffness=k_val, threshold=0.0, max_force=tau_max))
            self.lower_springs.append(ReLUSpring(stiffness=k_val, threshold=0.0, max_force=tau_max))

    def compute_torques(self, data: mujoco.MjData) -> np.ndarray:
        """Computes barrier restoring torques for all configured joints."""
        torques = np.zeros(len(self.joint_names))
        for i in range(len(self.joint_names)):
            q = data.qpos[self.qpos_indices[i]]
            qdot = data.qvel[self.dof_indices[i]] if len(data.qvel) > self.dof_indices[i] else 0.0
            q_min, q_max = self.limits[i]
            tol = self.tolerances[i]

            # Upper limit barrier
            upper_threshold = q_max - tol
            if q > upper_threshold:
                penetration = q - upper_threshold
                f = self.upper_springs[i].compute_scalar_force(penetration)
                tau = -f
                if self.dampings[i] > 0.0 and qdot > 0.0:
                    tau -= self.dampings[i] * qdot
                torques[i] = tau

            # Lower limit barrier
            lower_threshold = q_min + tol
            if q < lower_threshold:
                penetration = lower_threshold - q
                f = self.lower_springs[i].compute_scalar_force(penetration)
                tau = +f
                if self.dampings[i] > 0.0 and qdot < 0.0:
                    tau -= self.dampings[i] * qdot
                torques[i] = tau

        return torques

    def apply(self, model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
        """Computes torques and applies them directly into data.qfrc_applied."""
        torques = self.compute_torques(data)
        for dof_adr, tau in zip(self.dof_indices, torques):
            data.qfrc_applied[dof_adr] += tau
        return torques


def add_joint_limit_springs(
    model: mujoco.MjModel,
    tolerance: float | Sequence[float] = 0.08,
    max_torque: float | Sequence[float] | None = None,
    stiffness: float | Sequence[float] | None = None,
    damping: float | Sequence[float] = 0.0,
    joint_names: Sequence[str] | None = None,
) -> JointLimitSprings:
    """Creates and returns a JointLimitSprings barrier controller for the given model.

    Args:
        model: MuJoCo model.
        tolerance: Margin (in radians) before the hard joint limit where the ReLU spring activates.
        max_torque: Peak barrier torque at the joint limit. Defaults to 60.0 N·m.
        stiffness: Spring constant. If None, automatically computed as max_torque / tolerance
                   to ramp steeply towards maximum torque as the limit is approached.
        damping: Optional damping inside the limit barrier to prevent velocity rebound.
        joint_names: Specific joint names to protect. If None, auto-detects all limited joints.

    Returns:
        A JointLimitSprings instance that can be evaluated with .compute_torques(data) or .apply(model, data).
    """
    return JointLimitSprings(
        model=model,
        tolerance=tolerance,
        max_torque=max_torque,
        stiffness=stiffness,
        damping=damping,
        joint_names=joint_names,
    )

