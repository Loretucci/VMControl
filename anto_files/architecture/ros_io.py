"""ROS codecs. Importing the policy layer never requires generated ROS types."""

from importlib import import_module
from math import isfinite

from .contracts import (Detection, Detections, HandCommand, HandFeedback,
                        Kinematics, Reference, SelectedTarget, vector)


def types():
    try:
        module = import_module("vmc_interfaces.msg")
        if not hasattr(module, "Reference"):
            raise ImportError("Generated messages are missing")
        return module
    except ImportError as exc:
        raise RuntimeError("Build vmc_interfaces with colcon and source install/setup.bash first") from exc


def _header(msg, stamp, frame_id):
    msg.header.stamp.sec = int(stamp // 1_000_000_000)
    msg.header.stamp.nanosec = int(stamp % 1_000_000_000)
    msg.header.frame_id = frame_id


def stamp(msg):
    return int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)


def point(p):
    from geometry_msgs.msg import Point
    x, y, z = vector(p)
    return Point(x=x, y=y, z=z)


def read_point(p):
    return vector((p.x, p.y, p.z))


def write_detections(data):
    msg = types().DetectionArray()
    _header(msg, data.stamp_ns, data.frame_id)
    msg.sequence, msg.valid, msg.reason, msg.simulated = data.sequence, data.valid, data.reason, data.simulated
    for item in data.objects:
        obj = types().Detection()
        obj.center = point(item.center)
        obj.confidence, obj.radius_m, obj.detection_id = float(item.confidence), float(item.radius_m), item.detection_id
        msg.objects.append(obj)
    return msg


def read_detections(msg):
    return Detections(stamp(msg), msg.sequence, msg.header.frame_id,
                      tuple(Detection(read_point(d.center), d.confidence, d.radius_m, d.detection_id)
                            for d in msg.objects), msg.valid, msg.reason, msg.simulated)


def write_selected(data):
    msg = types().SelectedTarget()
    _header(msg, data.stamp_ns, data.frame_id)
    for name in ("sequence", "selection_id", "confidence", "radius_m", "valid", "reason", "simulated"):
        value = getattr(data, name)
        setattr(msg, name, float(value) if name in ("confidence", "radius_m") else value)
    msg.center = point(data.center)
    return msg


def read_selected(msg):
    if not isfinite(msg.confidence) or not 0 <= msg.confidence <= 1 or not isfinite(msg.radius_m) or msg.radius_m <= 0:
        raise ValueError("Selected target needs a finite confidence in 0..1 and a positive radius")
    return SelectedTarget(stamp(msg), msg.sequence, msg.selection_id, msg.header.frame_id,
                          read_point(msg.center), msg.confidence, msg.radius_m, msg.valid, msg.reason, msg.simulated)


HAND_FIELDS = ("available", "holding", "stopped", "width_m", "activation", "object_status", "fault",
               "current_raw", "position_echo", "requested_position", "requested_width_m", "command_id",
               "echo_ok", "reason", "simulated")


def write_hand(data):
    msg = types().GripperFeedback()
    _header(msg, data.stamp_ns, data.frame_id)
    for name in HAND_FIELDS:
        value = getattr(data, name)
        setattr(msg, name, float(value) if name in ("width_m", "requested_width_m") else value)
    return msg


def read_hand(msg):
    return HandFeedback(stamp_ns=stamp(msg), frame_id=msg.header.frame_id,
                        **{name: getattr(msg, name) for name in HAND_FIELDS})


def write_reference(data, *, include_hand=True):
    msg = types().Reference()
    _header(msg, data.stamp_ns, data.frame_id)
    for name in ("sequence", "reference_id", "kind", "valid", "table_z", "carry_z", "allow_close",
                 "allow_release", "reason", "simulated"):
        value = getattr(data, name)
        setattr(msg, name, float(value) if name in ("table_z", "carry_z") else value)
    msg.position, msg.comparison = point(data.position), point(data.comparison)
    msg.hand = write_hand(data.hand if include_hand else HandFeedback(frame_id=data.frame_id))
    return msg


def read_reference(msg):
    return Reference(stamp(msg), msg.sequence, msg.reference_id, msg.header.frame_id, msg.kind,
                     msg.valid, read_point(msg.position), read_point(msg.comparison), msg.table_z,
                     msg.carry_z, msg.allow_close, msg.allow_release, read_hand(msg.hand), msg.reason, msg.simulated)


def write_kinematics(data):
    msg = types().VmcKinematics()
    _header(msg, data.stamp_ns, data.frame_id)
    for name in ("reference_id", "robot_valid", "reference_valid", "tcp_speed", "reason", "simulated"):
        value = getattr(data, name)
        setattr(msg, name, float(value) if name == "tcp_speed" else value)
    msg.tcp, msg.fingertips, msg.target = point(data.tcp), point(data.fingertips), point(data.target)
    msg.source_points = [point(p) for p in data.source_points]
    msg.target_points = [point(p) for p in data.target_points]
    return msg


def read_kinematics(msg):
    return Kinematics(stamp(msg), msg.header.frame_id, msg.reference_id, msg.robot_valid,
                      msg.reference_valid, read_point(msg.tcp), read_point(msg.fingertips),
                      read_point(msg.target), msg.tcp_speed, tuple(read_point(p) for p in msg.source_points),
                      tuple(read_point(p) for p in msg.target_points), msg.reason, msg.simulated)


def write_command(data, frame_id):
    msg = types().GripperCommand()
    _header(msg, data.stamp_ns, frame_id)
    for name in ("command_id", "reference_id", "width_m", "force_setting", "stop", "reason", "simulated"):
        value = getattr(data, name)
        setattr(msg, name, float(value) if name == "width_m" else value)
    return msg


def read_command(msg):
    return HandCommand(stamp(msg), msg.command_id, msg.reference_id, msg.width_m,
                       msg.force_setting, msg.stop, msg.reason, msg.simulated)


def guarded(node, function):
    """Reject malformed external inputs without killing the shared executor."""
    def callback(msg):
        try:
            return function(msg)
        except (TypeError, ValueError, OverflowError) as exc:
            node.get_logger().warning(f"Rejected input: {exc}", throttle_duration_sec=2.0)
    return callback
