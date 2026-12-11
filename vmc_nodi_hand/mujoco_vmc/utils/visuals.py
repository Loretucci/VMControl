"""Visualization utilities for Virtual Mechanism springs, dampers, and anchor points in MuJoCo viewer."""

from __future__ import annotations

from typing import Sequence
import mujoco
import numpy as np


def draw_sphere(
    scene: mujoco.MjvScene,
    pos: Sequence[float] | np.ndarray,
    radius: float = 0.012,
    rgba: Sequence[float] | np.ndarray | None = None,
) -> bool:
    """Draws a visual sphere at the specified position in the MuJoCo viewer user scene."""
    if scene.ngeom >= scene.maxgeom:
        return False

    color = np.asarray(rgba, dtype=np.float32) if rgba is not None else np.array([0.2, 0.6, 1.0, 0.8], dtype=np.float32)
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=np.array([float(radius), 0.0, 0.0]),
        pos=np.asarray(pos, dtype=float),
        mat=np.eye(3).flatten(),
        rgba=color,
    )
    scene.ngeom += 1
    return True


def draw_capsule_line(
    scene: mujoco.MjvScene,
    p1: Sequence[float] | np.ndarray,
    p2: Sequence[float] | np.ndarray,
    radius: float = 0.0035,
    rgba: Sequence[float] | np.ndarray | None = None,
) -> bool:
    """Draws a 3D capsule line connecting two points in space."""
    if scene.ngeom >= scene.maxgeom:
        return False

    pos1 = np.asarray(p1, dtype=float)
    pos2 = np.asarray(p2, dtype=float)
    disp = pos2 - pos1
    dist = float(np.linalg.norm(disp))
    if dist < 1e-4:
        return False

    midpoint = (pos1 + pos2) / 2.0
    z_axis = disp / dist
    ref = np.array([1.0, 0.0, 0.0]) if abs(z_axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(ref, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    mat = np.column_stack([x_axis, y_axis, z_axis]).flatten()

    color = np.asarray(rgba, dtype=np.float32) if rgba is not None else np.array([0.1, 0.9, 0.3, 0.8], dtype=np.float32)

    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        size=np.array([float(radius), dist / 2.0, 0.0]),
        pos=midpoint,
        mat=mat,
        rgba=color,
    )
    scene.ngeom += 1
    return True


def draw_spring_damper(
    scene: mujoco.MjvScene,
    p_source: Sequence[float] | np.ndarray,
    p_target: Sequence[float] | np.ndarray,
    radius: float = 0.004,
    nominal_len: float = 0.0,
    max_extension: float = 0.12,
    draw_anchor: bool = True,
    anchor_radius: float = 0.012,
    anchor_rgba: Sequence[float] | None = None,
) -> bool:
    """Draws a visual spring-damper connection with dynamic color-coding based on extension.

    Color transitions dynamically:
      - Green/Cyan when at rest (displacement ≈ nominal_len)
      - Yellow at moderate stretch
      - Red/Orange at high tension/compression
    """
    pos_src = np.asarray(p_source, dtype=float)
    pos_tgt = np.asarray(p_target, dtype=float)
    disp = float(np.linalg.norm(pos_tgt - pos_src))

    if draw_anchor:
        a_color = anchor_rgba or [0.95, 0.3, 0.2, 0.85]
        draw_sphere(scene, pos_tgt, radius=anchor_radius, rgba=a_color)

    stretch = abs(disp - nominal_len)
    ratio = min(1.0, stretch / max(1e-4, max_extension))
    # Gradient: Green (0.1, 0.9, 0.3) -> Yellow (0.9, 0.9, 0.1) -> Red (1.0, 0.2, 0.1)
    r = float(min(1.0, 2.0 * ratio))
    g = float(min(1.0, 2.0 * (1.0 - ratio)))
    b = 0.2
    spring_rgba = np.array([r, g, b, 0.85], dtype=np.float32)

    return draw_capsule_line(scene, pos_src, pos_tgt, radius=radius, rgba=spring_rgba)


def render_mechanism_springs(
    scene: mujoco.MjvScene,
    mechanism: Any,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    radius: float = 0.004,
    draw_anchors: bool = True,
) -> None:
    """Renders all virtual spring-damper connections in a VirtualMechanism.

    Queries source and target positions directly from the connection objects.
    """
    for conn in mechanism.connections:
        p_src = conn.source.get_state(model, data).position
        p_tgt = conn.target.get_state(model, data).position
        draw_spring_damper(
            scene=scene,
            p_source=p_src,
            p_target=p_tgt,
            radius=radius,
            draw_anchor=draw_anchors,
        )

