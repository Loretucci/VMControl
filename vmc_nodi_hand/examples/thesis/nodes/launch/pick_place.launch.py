#!/usr/bin/env python3
"""[NEW 25/11/2026] Launch of the whole pick & place (node architecture, card 20; step 7).

    ros2 launch examples/thesis/nodes/launch/pick_place.launch.py mode:=sim            (laptop, simulation)
    ros2 launch examples/thesis/nodes/launch/pick_place.launch.py mode:=lab            (PC GPU, DRY RUN by default)
    ros2 launch examples/thesis/nodes/launch/pick_place.launch.py mode:=lab dry_run:=false    (ROBOT MOVES)

Before it, in the terminal: `source /opt/ros/humble/setup.bash`, `source <repo>/install/setup.bash`, ROS_DOMAIN_ID
and, in lab, FASTRTPS_DEFAULT_PROFILES_FILE (the launch REFUSES to start in lab without it). In simulation the launch
sets ROS_LOCALHOST_ONLY=1 for its processes.

Processes (each one a python3 script in examples/thesis, cwd = examples/thesis):
  sim: vmc (simulated robot, fake camera and gripper, /clock), orchestrators (use_sim_time), diagnosis, rosbag
  lab: vmc (--update-state --publish-torques), orchestrators, camera (venv yolo), gripper driver, diagnosis, rosbag
       (the FR3 driver runs on the PC del Julia: not launched here)
  dry_run (lab, default true): torques on /prova/coppie, hand commands on /prova/gripper: neither the arm nor the
       hand moves. legacy:=true: the vmc converts the OLD camera/gripper topics (decision 19).
When the vmc exits (viewer closed, --duration, Ctrl+C) the whole launch stops.

Arguments (name:=value): mode, dry_run, legacy, camera, gripper, diagnosis, record, bag_dir, python_vmc,
python_yolo, vmc_args, orch_args (extra options appended to the vmc / orchestrators command lines).
[NEW 26/11/2026] Shared parameters (one source: nodes/interfaces.py DEFAULTS, passed from here to EVERY process that
uses them): drop:="X Y", table_z, tip_clearance, grasp_width, object_width_min, object_width_max. Change them here,
never in vmc_args / orch_args (the nodes would disagree).
"""

import os
import shlex
import sys
import time
from pathlib import Path

THESIS_DIR = Path(__file__).resolve().parents[2]          # examples/thesis
if str(THESIS_DIR) not in sys.path:
    sys.path.insert(0, str(THESIS_DIR))
from nodes.interfaces import DEFAULTS as SHARED            # [NEW 26/11/2026] shared parameters (no ROS needed)

DEFAULTS = {
    "mode": "sim", "dry_run": "true", "legacy": "false", "camera": "true", "gripper": "true", "diagnosis": "true",
    "record": "true", "bag_dir": "~/tesi_bags", "python_vmc": "", "python_yolo": "~/venvs/yolo/bin/python3",
    "vmc_args": "", "orch_args": "",
    # [NEW 26/11/2026] shared parameters, defaults from interfaces.DEFAULTS
    "drop": " ".join(str(v) for v in SHARED["drop"]), "table_z": str(SHARED["table_z"]),
    "tip_clearance": str(SHARED["tip_clearance"]), "grasp_width": str(SHARED["grasp_width"]),
    "object_width_min": str(SHARED["object_width_min"]), "object_width_max": str(SHARED["object_width_max"]),
}
SCENE = ["--scene", "fr3_robotiq/scene_h5.xml"]
SIM_BALL = ["--sim-ball", "0.627", "0.085", "0.0486"]
LAB_GAINS = ["--gripper-kp", "100", "--gripper-torque", "5", "--stiffness", "1500",
             "--max-force", "2", "--soft-stiffness", "150", "--soft-force", "9", "--damping", "40",
             "--funnel-force", "20", "--funnel-slope", "2.5", "--table-force", "15",
             "--table-d0", "0.012"]
SIM_TIME = ["--ros-args", "-p", "use_sim_time:=true"]
CONTRACT_TOPICS = ["/perception/balls", "/goal_object", "/gripper/state", "/target", "/vmc/tcp", "/vmc/home",
                   "/hand/finger_distance", "/diagnostics"]


def _true(v):
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def build_processes(cfg, env=None, now=None):
    """cfg: dict of the launch arguments (strings). Returns [(name, cmd list, extra env dict)].
    Pure Python: tested without ROS."""
    env = os.environ if env is None else env
    c = {**DEFAULTS, **cfg}
    mode = c["mode"]
    if mode not in ("sim", "lab"):
        raise ValueError(f"mode must be sim or lab, not {mode!r}")
    sim, dry, legacy = mode == "sim", _true(c["dry_run"]), _true(c["legacy"])
    py = os.path.expanduser(c["python_vmc"] or ("python3" if sim else "~/venvs/vmc/bin/python3"))
    py_yolo = os.path.expanduser(c["python_yolo"])
    extra_env = {"ROS_LOCALHOST_ONLY": "1"} if sim else {}
    if not sim and not env.get("FASTRTPS_DEFAULT_PROFILES_FILE"):
        raise RuntimeError("mode:=lab without FASTRTPS_DEFAULT_PROFILES_FILE: export it first "
                           "(export FASTRTPS_DEFAULT_PROFILES_FILE=~/fastdds_robotnet.xml)")
    # [NEW 26/11/2026] shared parameters: the same values to every process that uses them
    drop = c["drop"].split()
    if len(drop) != 2:
        raise ValueError(f"drop must be 'X Y', not {c['drop']!r}")
    table = ["--table-z", c["table_z"]]
    clearance = ["--tip-clearance", c["tip_clearance"]]
    grasp = ["--grasp-width", c["grasp_width"]]
    obj = ["--object-width-min", c["object_width_min"], "--object-width-max", c["object_width_max"]]
    procs = []
    # vmc
    vmc = [py, "nodes/vmc_node.py", *SCENE, "--drop", *drop, *table, *clearance, *grasp, *obj]
    if sim:
        vmc += SIM_BALL
    else:
        vmc += ["--update-state", "--publish-torques", *LAB_GAINS]
        if dry:
            vmc += ["--torque-pub-topic", "/prova/coppie", "--gripper-cmd-topic", "/prova/gripper"]
        if legacy:
            vmc += ["--legacy-topics"]
    vmc += shlex.split(c["vmc_args"])
    procs.append(("vmc", vmc, extra_env))
    # orchestrators
    orch = [py, "nodes/orchestrators_node.py", "--drop", *drop, *table, *clearance, *grasp]
    if not sim:
        orch += ["--confirm-tol", "0"] + (["--cmd-topic", "/prova/gripper"] if dry else [])
    orch += shlex.split(c["orch_args"]) + (SIM_TIME if sim else [])
    procs.append(("orchestrators", orch, extra_env))
    # devices (lab only: in simulation the vmc is the camera and the gripper)
    if not sim and _true(c["camera"]):
        procs.append(("camera", [py_yolo, "nodes/camera_node.py", "--device", "0"]
                      + (["--legacy-topic", "/h4/ball_pose"] if legacy else []), extra_env))
    if not sim and _true(c["gripper"]):
        procs.append(("gripper", [py, "nodes/gripper_node.py", "--ros-args",          # driver: ROS parameters
                                  "-p", f"object_width_min:={c['object_width_min']}",
                                  "-p", f"object_width_max:={c['object_width_max']}"], extra_env))
    # diagnosis
    if _true(c["diagnosis"]):
        procs.append(("diagnosis", [py, "nodes/diagnosis_node.py"]
                      + (["--streams", "camera", "gripper", *SIM_TIME] if sim else []), extra_env))
    # rosbag
    if _true(c["record"]):
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(now))
        out = os.path.join(os.path.expanduser(c["bag_dir"]), f"{mode}{'_dry' if (dry and not sim) else ''}_{stamp}")
        topics = list(CONTRACT_TOPICS)
        if sim:
            topics += ["/clock"]
        else:
            topics += ["/robot1/franka/joint_states",
                       "/prova/coppie" if dry else "/robot1/torque_subscriber_controller/external_torques"]
            if dry:
                topics += ["/prova/gripper"]
            if legacy:
                topics += ["/h4/ball_pose", "/gripper/current_distance", "/gripper/object_detected"]
        procs.append(("rosbag", ["ros2", "bag", "record", "-o", out, *topics], extra_env))
    return procs


def generate_launch_description():
    from launch import LaunchDescription
    from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess, LogInfo, OpaqueFunction,
                                RegisterEventHandler)
    from launch.event_handlers import OnProcessExit
    from launch.events import Shutdown
    from launch.substitutions import LaunchConfiguration

    def setup(context):
        cfg = {k: LaunchConfiguration(k).perform(context) for k in DEFAULTS}
        actions, vmc_action = [], None
        for name, cmd, extra_env in build_processes(cfg):
            p = ExecuteProcess(cmd=cmd, cwd=str(THESIS_DIR), name=name, output="screen",
                               additional_env=extra_env, sigterm_timeout="5")
            actions.append(LogInfo(msg=f"[launch] {name}: {' '.join(cmd)}"))
            actions.append(p)
            if name == "vmc":
                vmc_action = p
        actions.append(RegisterEventHandler(OnProcessExit(
            target_action=vmc_action,
            on_exit=[LogInfo(msg="[launch] vmc exited: stopping everything"),
                     EmitEvent(event=Shutdown(reason="vmc exited"))])))
        return actions

    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in DEFAULTS.items()]
                             + [OpaqueFunction(function=setup)])
