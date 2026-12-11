"""Utilities for selective robot state synchronization."""

from __future__ import annotations

import threading
from typing import Sequence
import mujoco
import numpy as np


class RobotStateSynchronizer:
    """Selectively synchronizes robot joint states in a MuJoCo simulation.

    Allows resetting/injecting real-robot joint positions and velocities into data.qpos
    and data.qvel without disturbing other simulated bodies (e.g. moving masses,
    free-floating objects, or pendulums) in the MuJoCo world.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        joint_names: Sequence[str] | None = None,
    ) -> None:
        """Initialize the synchronizer for a specific robot within the model.

        Args:
            model: The compiled MuJoCo model.
            joint_names: Sequence of joint names corresponding to the robot.
                         If None, automatically matches joints starting with 'fr3_joint'.
        """
        self.model = model
        self._lock = threading.Lock()

        if joint_names is None:
            # Auto-detect fr3 joint names
            matched = []
            for j_id in range(model.njnt):
                name = model.joint(j_id).name
                if name.startswith("fr3_joint"):
                    matched.append(name)
            joint_names = matched or [f"fr3_joint{i+1}" for i in range(7)]

        self.joint_names = list(joint_names)
        self.joint_ids: list[int] = []
        self.qpos_indices: list[int] = []
        self.qvel_indices: list[int] = []

        for name in self.joint_names:
            j_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if j_id == -1:
                raise ValueError(f"Joint '{name}' not found in model.")
            self.joint_ids.append(j_id)

            qpos_adr = model.jnt_qposadr[j_id]
            qvel_adr = model.jnt_dofadr[j_id]
            self.qpos_indices.append(qpos_adr)
            self.qvel_indices.append(qvel_adr)

        self.num_joints = len(self.joint_names)

    def set_state(
        self,
        data: mujoco.MjData,
        qpos: Sequence[float] | np.ndarray,
        qvel: Sequence[float] | np.ndarray | None = None,
        forward: bool = True,
    ) -> None:
        """Selectively reset/update the robot joint state in MuJoCo.

        Only the robot joint coordinates in data.qpos and data.qvel are updated.
        All other bodies and simulated masses remain completely unaffected.

        Args:
            data: The MuJoCo simulation data instance.
            qpos: Desired joint positions for the robot (length equal to num_joints).
            qvel: Desired joint velocities for the robot (optional). If None, existing
                  robot velocities or zeros are retained.
            forward: If True, calls mujoco.mj_forward() to immediately synchronize
                     kinematics, geometries, and Jacobians.
        """
        qpos_arr = np.asarray(qpos, dtype=float).flatten()
        if len(qpos_arr) != self.num_joints:
            raise ValueError(
                f"Expected {self.num_joints} joint positions, got {len(qpos_arr)}."
            )

        qvel_arr = np.asarray(qvel, dtype=float).flatten() if qvel is not None else None
        if qvel_arr is not None and len(qvel_arr) != self.num_joints:
            raise ValueError(
                f"Expected {self.num_joints} joint velocities, got {len(qvel_arr)}."
            )

        with self._lock:
            # Selectively inject robot positions
            for idx, qpos_adr in enumerate(self.qpos_indices):
                data.qpos[qpos_adr] = qpos_arr[idx]

            # Selectively inject robot velocities if provided
            if qvel_arr is not None:
                for idx, qvel_adr in enumerate(self.qvel_indices):
                    data.qvel[qvel_adr] = qvel_arr[idx]

            # Update kinematics and collision data without advancing time
            if forward:
                mujoco.mj_forward(self.model, data)

    def get_state(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        """Extract the current joint positions and velocities of the robot."""
        with self._lock:
            qpos = np.array([data.qpos[adr] for adr in self.qpos_indices], dtype=float)
            qvel = np.array([data.qvel[adr] for adr in self.qvel_indices], dtype=float)
            return qpos, qvel

