"""Launch the concurrent components; the existing FR3 driver is external.

Use start_* switches to split the PC2 host and the VMC container. All paths and
Python interpreters are explicit. Simulation is the default mode.
"""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration


def _processes(context, directory):
    def value(name):
        return LaunchConfiguration(name).perform(context)

    def flag(name):
        item = value(name).lower()
        if item not in ("true", "false"):
            raise ValueError(f"{name} must be true or false")
        return item == "true"

    mode = value("mode")
    if mode not in ("simulation", "real"):
        raise ValueError("mode must be simulation or real")
    if mode != "real" and (flag("hardware_hand") or flag("publish_torques")):
        raise ValueError("Physical hand/torque commands require mode:=real")
    shared = ["--config", value("config")] if value("config") else []
    actions = []

    def add(name, script, options):
        if flag(f"start_{name}"):
            actions.append(ExecuteProcess(cmd=[value(f"{name}_python"), "-u", str(directory/script),
                                              *shared, *options], cwd=str(directory), output="screen"))

    camera = ["--device", value("device"), "--period", value("camera_period")]
    if flag("mock_camera"):
        camera.append("--mock")
    for key, option in (("calibration", "--calib"), ("camera_settings", "--settings"),
                        ("model_weight", "--model-weight"), ("zdf", "--zdf")):
        if value(key):
            camera.extend([option, value(key)])
    add("camera", "camera_process.py", camera)
    hand = ["--port", value("gripper_port")]
    if flag("hardware_hand"):
        hand.append("--hardware")
    add("hand", "gripper_process.py", hand)
    add("orchestrators", "orchestrators_main.py", [])
    vmc = []
    if mode == "real":
        vmc.append("--real")
    if flag("publish_torques"):
        vmc.append("--publish-torques")
    if flag("viewer"):
        vmc.append("--viewer")
    if flag("reliable"):
        vmc.append("--reliable")
    if value("scene"):
        vmc.extend(["--scene", value("scene")])
    add("vmc", "vmc_process.py", vmc)
    add("diagnostics", "diagnostics_process.py", [])
    return actions


def generate_launch_description():
    directory = Path(__file__).resolve().parent
    defaults = {"mode": "simulation", "config": "", "hardware_hand": "false", "publish_torques": "false",
                "mock_camera": "true", "viewer": "false", "reliable": "false", "scene": "",
                "gripper_port": "/dev/ttyUSB0", "device": "0", "camera_period": "0.5",
                "calibration": "", "camera_settings": "", "model_weight": "", "zdf": ""}
    for name in ("camera", "hand", "orchestrators", "vmc", "diagnostics"):
        defaults[f"start_{name}"] = "true"
        defaults[f"{name}_python"] = "python3"
    return LaunchDescription([*[DeclareLaunchArgument(key, default_value=val) for key, val in defaults.items()],
                              OpaqueFunction(function=_processes, args=[directory])])
