"""Schema/codec and graph checks with strict message doubles, NOT a ROS/DDS test."""

from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from architecture import ros_io
from architecture.config import Config
from architecture.contracts import Detection, Detections, HandCommand
from test_policies import T, hand, reference, geometry, selected

ROOT = Path(__file__).resolve().parents[1]


def message_class(name, fields):
    def set_attr(self, key, value):
        expected = fields[key]
        if not isinstance(value, expected):
            raise TypeError(f"{name}.{key} expects {expected.__name__}, received {type(value).__name__}")
        object.__setattr__(self, key, value)
    def init(self, **kwargs):
        for key, factory in fields.items():
            setattr(self, key, factory())
        for key, value in kwargs.items():
            setattr(self, key, value)
    return type(name, (), {"__slots__": tuple(fields), "__init__": init, "__setattr__": set_attr})


def message_modules():
    """Read allowed fields from the actual .msg definitions, including nesting."""
    time_type = message_class("Time", {"sec": int, "nanosec": int})
    header_type = message_class("Header", {"stamp": time_type, "frame_id": str})
    point_type = message_class("Point", {"x": float, "y": float, "z": float})
    known = {"std_msgs/Header": header_type, "geometry_msgs/Point": point_type,
             "uint8": int, "uint32": int, "uint64": int, "float64": float, "bool": bool, "string": str}
    messages = ModuleType("vmc_interfaces.msg")
    # Resolve dependencies in the same package without silently inventing fields.
    pending = list((ROOT/"vmc_interfaces/msg").glob("*.msg"))
    while pending:
        progress = False
        for path in list(pending):
            parsed = [line.split("#", 1)[0].strip().split() for line in path.read_text().splitlines()]
            pairs = [p for p in parsed if p and "=" not in p[1]]
            if any(t.removesuffix("[]") not in known for t, _ in pairs):
                continue
            cls = message_class(path.stem, {field: (list if kind.endswith("[]") else known[kind]) for kind, field in pairs})
            known[f"vmc_interfaces/{path.stem}"] = cls
            setattr(messages, path.stem, cls)
            pending.remove(path)
            progress = True
        if not progress:
            raise AssertionError(f"Unresolved message dependencies: {pending}")
    interface_package, geometry_package, geometry_messages = ModuleType("vmc_interfaces"), ModuleType("geometry_msgs"), ModuleType("geometry_msgs.msg")
    interface_package.msg, geometry_package.msg, geometry_messages.Point = messages, geometry_messages, point_type
    return {"vmc_interfaces": interface_package, "vmc_interfaces.msg": messages,
            "geometry_msgs": geometry_package, "geometry_msgs.msg": geometry_messages}


class CodecTests(unittest.TestCase):
    def setUp(self):
        self.modules = patch.dict(sys.modules, message_modules())
        self.modules.start()
        self.addCleanup(self.modules.stop)

    def test_every_snapshot_round_trips_and_preserves_nested_source_timestamp(self):
        samples = [(Detections(T, 1, "fr3_link0", (Detection((.6, 0., .05), .9),), simulated=True),
                    ros_io.write_detections, ros_io.read_detections),
                   (selected(), ros_io.write_selected, ros_io.read_selected),
                   (hand(), ros_io.write_hand, ros_io.read_hand),
                   (reference(T+100, hand=hand(T)), ros_io.write_reference, ros_io.read_reference),
                   (geometry(reference()), ros_io.write_kinematics, ros_io.read_kinematics),
                   (HandCommand(T, 123, 456, .001, simulated=True),
                    lambda x: ros_io.write_command(x, "fr3_link0"), ros_io.read_command)]
        for snapshot, write, read in samples:
            with self.subTest(type=type(snapshot).__name__):
                self.assertEqual(read(write(snapshot)), snapshot)
        forwarded = ros_io.read_reference(ros_io.write_reference(reference(T+100, hand=hand(T))))
        self.assertEqual(forwarded.hand.stamp_ns, T)
        self.assertNotEqual(forwarded.hand.stamp_ns, forwarded.stamp_ns)

    def test_malformed_numeric_data_rejected_before_reaching_controller(self):
        msg = ros_io.write_reference(reference())
        msg.table_z = float("nan")
        with self.assertRaises(ValueError):
            ros_io.read_reference(msg)
        msg = ros_io.write_kinematics(geometry(reference()))
        msg.tcp_speed = float("nan")
        with self.assertRaises(ValueError):
            ros_io.read_kinematics(msg)
        # JSON permits integral heights, whereas ROS float64 setters need floats.
        self.assertIsInstance(ros_io.write_reference(reference(table_z=0, carry_z=1)).table_z, float)

    def test_only_pmg_receives_forwarded_gripper_feedback(self):
        r = reference(T+100, hand=hand(T, holding=True, width_m=.066))
        motion = ros_io.read_reference(ros_io.write_reference(r, include_hand=False))
        comparison = ros_io.read_reference(ros_io.write_reference(r))
        self.assertEqual(motion.position, comparison.position)
        self.assertEqual(motion.reference_id, comparison.reference_id)
        self.assertEqual(motion.hand.stamp_ns, 0)
        self.assertFalse(motion.hand.available)
        self.assertEqual(comparison.hand, r.hand)

    def test_node_subscriptions_match_the_agreed_graph(self):
        class Node:
            def __init__(self, name):
                self.name, self.inputs, self.outputs = name, [], []
            def create_publisher(self, cls, topic, qos):
                self.outputs.append(topic)
                return SimpleNamespace(publish=lambda msg: None)
            def create_subscription(self, cls, topic, callback, qos):
                self.inputs.append(topic)
            def create_timer(self, period, callback):
                return None
            def create_service(self, cls, name, callback):
                return None
        node_module, service_module = ModuleType("rclpy.node"), ModuleType("std_srvs.srv")
        node_module.Node, service_module.Trigger = Node, object
        with patch.dict(sys.modules, {"rclpy": ModuleType("rclpy"), "rclpy.node": node_module,
                                     "std_srvs": ModuleType("std_srvs"), "std_srvs.srv": service_module}):
            from architecture import pmc, pgoal, pmg
            c = Config()
            nodes = [module.make_node(c) for module in (pmc, pgoal, pmg)]
        self.assertEqual([n.name for n in nodes], ["pmc", "pgoal", "pmg"])
        self.assertEqual(nodes[0].inputs, [c.detections_topic])
        self.assertEqual(set(nodes[1].inputs), {c.selected_topic, c.hand_feedback_topic})
        self.assertEqual(set(nodes[2].inputs), {c.comparison_topic, c.kinematics_topic})
        self.assertNotIn(c.hand_feedback_topic, nodes[2].inputs)
        self.assertEqual(nodes[2].outputs, [c.hand_command_topic])


if __name__ == "__main__":
    unittest.main()
