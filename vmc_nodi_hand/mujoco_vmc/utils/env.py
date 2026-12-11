"""Environment and model loading utilities for MuJoCo Virtual Model Control."""

from __future__ import annotations

import os
from pathlib import Path
import re
import mujoco

# Standard locations for custom environments
_PACKAGE_DIR = Path(__file__).resolve().parent.parent
_CUSTOM_ENVS_DIRS = [
    _PACKAGE_DIR.parent / "custom_envs",
    _PACKAGE_DIR / "custom_envs",
]


def resolve_menagerie_path(override_path: str | Path | None = None) -> Path:
    """Locates the MuJoCo Menagerie directory.

    Searches:
    1. Explicit override_path argument.
    2. MUJOCO_MENAGERIE_PATH environment variable.
    3. ./mujoco_menagerie relative to current directory or repository root.
    """
    if override_path is not None:
        p = Path(override_path).resolve()
        if p.exists():
            return p

    env_var = os.environ.get("MUJOCO_MENAGERIE_PATH")
    if env_var:
        p = Path(env_var).resolve()
        if p.exists():
            return p

    # Check common relative locations
    cwd = Path.cwd()
    repo_root = _PACKAGE_DIR.parent
    candidates = [
        cwd / "mujoco_menagerie",
        repo_root / "mujoco_menagerie",
        repo_root.parent / "mujoco_menagerie",
    ]
    for c in candidates:
        if c.exists() and (c / "franka_fr3").exists():
            return c.resolve()

    # Fallback to repo_root / "mujoco_menagerie"
    return repo_root / "mujoco_menagerie"


def get_custom_env_path(name_or_path: str | Path) -> Path:
    """Finds the absolute path to a custom environment XML file."""
    p = Path(name_or_path)
    if p.is_file():
        return p.resolve()

    filename = p.name
    for env_dir in _CUSTOM_ENVS_DIRS:
        candidate = env_dir / filename
        if candidate.is_file():
            return candidate.resolve()

    raise FileNotFoundError(
        f"Custom environment '{name_or_path}' not found in: {[str(d) for d in _CUSTOM_ENVS_DIRS]}"
    )


def sync_custom_envs(menagerie_path: str | Path | None = None) -> None:
    """Ensures custom environment XMLs are symlinked into the Menagerie directory.

    This ensures that legacy or third-party scripts referencing
    'mujoco_menagerie/franka_fr3/scene_waypoints.xml' continue to work seamlessly.
    """
    menagerie = resolve_menagerie_path(menagerie_path)
    target_dir = menagerie / "franka_fr3"
    if not target_dir.exists():
        return

    for env_dir in _CUSTOM_ENVS_DIRS:
        if env_dir.exists():
            for xml_file in env_dir.glob("*.xml"):
                dest = target_dir / xml_file.name
                if not dest.exists():
                    try:
                        dest.symlink_to(xml_file.resolve())
                    except OSError:
                        # Fallback to copy if symlink is not permitted (e.g. Windows without dev mode)
                        import shutil
                        shutil.copy2(xml_file, dest)


def load_env(
    name_or_path: str | Path,
    menagerie_path: str | Path | None = None,
) -> mujoco.MjModel:
    """Loads a MuJoCo model, resolving custom environments and Menagerie assets automatically.

    Handles MuJoCo's nested include resolution by inspecting XML files and leveraging
    MjSpec composition when needed.

    Args:
        name_or_path: File name (e.g. 'scene_waypoints.xml') or path to an XML file.
        menagerie_path: Optional path to the MuJoCo Menagerie directory.

    Returns:
        mujoco.MjModel: Compiled MuJoCo model.
    """
    menagerie = resolve_menagerie_path(menagerie_path)
    fr3_dir = menagerie / "franka_fr3"

    # Ensure symlinks exist in menagerie directory
    sync_custom_envs(menagerie)

    # 1. Try loading via Menagerie symlink first if in franka_fr3
    target_xml = fr3_dir / Path(name_or_path).name
    if target_xml.is_file():
        try:
            return mujoco.MjModel.from_xml_path(str(target_xml))
        except Exception:
            pass

    # 2. Try loading from direct path
    try:
        if Path(name_or_path).is_file():
            return mujoco.MjModel.from_xml_path(str(Path(name_or_path).resolve()))
    except Exception:
        pass

    # 3. Robust MjSpec fallback: load base robot and attach custom worldbody elements
    env_file = get_custom_env_path(name_or_path)
    xml_content = env_file.read_text()

    # If the custom env includes scene.xml, strip the include and attach bodies to base Menagerie scene
    if 'include file="scene.xml"' in xml_content or '<include' in xml_content:
        base_scene = fr3_dir / "scene.xml"
        if not base_scene.exists():
            raise FileNotFoundError(f"Base robot scene not found at {base_scene}.")

        base_spec = mujoco.MjSpec.from_file(str(base_scene))

        # Remove <include .../> line to prevent nested relative path errors
        cleaned_xml = re.sub(r'<include\s+file="[^"]*"\s*/>', '', xml_content)
        env_spec = mujoco.MjSpec.from_string(cleaned_xml)

        for body in list(env_spec.worldbody.bodies):
            frame = base_spec.worldbody.add_frame()
            frame.attach_body(body, '', '')

        return base_spec.compile()

    return mujoco.MjModel.from_xml_path(str(env_file))

