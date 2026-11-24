"""Launch wiring and default-mode checks without starting ROS child processes."""

import importlib.util
from pathlib import Path
from types import ModuleType
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class LaunchTests(unittest.TestCase):
    def setUp(self):
        class Action:
            def __init__(self, *args, **kwargs):
                self.args, self.kwargs = args, kwargs
        class LaunchConfiguration:
            def __init__(self, name):
                self.name = name
            def perform(self, context):
                return context[self.name]
        modules = {name: ModuleType(name) for name in ("launch", "launch.actions", "launch.substitutions")}
        modules["launch"].LaunchDescription = lambda actions: actions
        for name in ("DeclareLaunchArgument", "ExecuteProcess", "OpaqueFunction"):
            setattr(modules["launch.actions"], name, type(name, (Action,), {}))
        modules["launch.substitutions"].LaunchConfiguration = LaunchConfiguration
        self.patched = patch.dict(sys.modules, modules)
        self.patched.start()
        self.addCleanup(self.patched.stop)
        spec = importlib.util.spec_from_file_location("architecture_launch_check", ROOT/"architecture.launch.py")
        self.launch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.launch)
        self.defaults = {a.args[0]: a.kwargs["default_value"]
                         for a in self.launch.generate_launch_description() if type(a).__name__ == "DeclareLaunchArgument"}

    def test_defaults_start_five_processes_without_physical_commands(self):
        actions = self.launch._processes(self.defaults, ROOT)
        self.assertEqual(len(actions), 5)
        commands = [a.kwargs["cmd"] for a in actions]
        self.assertEqual(sum("orchestrators_main.py" in " ".join(c) for c in commands), 1)
        for command in commands:
            self.assertTrue(Path(command[2]).is_file())
            self.assertNotIn("--hardware", command)
            self.assertNotIn("--publish-torques", command)
        self.assertIn("--mock", commands[0])

    def test_simulation_rejects_hardware_flags(self):
        for flag in ("hardware_hand", "publish_torques"):
            with self.assertRaises(ValueError):
                self.launch._processes(dict(self.defaults, **{flag: "true"}), ROOT)

    def test_container_subset_only_launches_vmc(self):
        values = dict(self.defaults, mode="real", publish_torques="true", vmc_python="/opt/venv/bin/python")
        values.update({f"start_{name}": "false" for name in ("camera", "hand", "orchestrators", "diagnostics")})
        actions = self.launch._processes(values, ROOT)
        self.assertEqual(len(actions), 1)
        cmd = actions[0].kwargs["cmd"]
        self.assertEqual(cmd[0], "/opt/venv/bin/python")
        self.assertIn("--real", cmd)
        self.assertIn("--publish-torques", cmd)


if __name__ == "__main__":
    unittest.main()
