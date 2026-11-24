"""Pgoal: derive the motion and comparison targets from vision and G feedback.

This policy never writes torques or gripper commands. Local latches preserve a
drop until opening completes. Fresh selected positions continue to update the
pick target while G opens or closes; only confirmed grasp selects the drop.
"""

from math import dist

from .config import Config
from .contracts import DROP, HOLD, HOME, PICK, HandFeedback, Reference, SelectedTarget, fresh


class Pgoal:
    def __init__(self, config: Config):
        self.c = config
        self.selected = SelectedTarget(frame_id=config.frame_id)
        self.hand = HandFeedback(frame_id=config.frame_id)
        self.table_z = config.table_z
        self.sequence = 0
        self.reference_id = 0
        self.intent = None
        self.carrying = False
        self.releasing = False
        self.reset_stamp = 0
        self.last_missed_command = -1
        self.last_pick = None
        self.fault = ""
        self.completed_cycles = 0

    def update_selected(self, selected):
        if selected.frame_id == self.c.frame_id and selected.stamp_ns >= self.selected.stamp_ns:
            self.selected = selected

    def update_hand(self, hand):
        if hand.frame_id == self.c.frame_id and hand.stamp_ns >= self.hand.stamp_ns:
            self.hand = hand

    def reset_fault(self):
        self.fault = ""
        self.carrying = self.releasing = False
        self.reset_stamp = self.hand.stamp_ns

    def _reference(self, now, kind, position=(0., 0., 0.), comparison=None,
                   valid=True, close=False, release=False, reason="", selection_id=0):
        intent = (kind, selection_id)
        if intent != self.intent:
            self.reference_id = max(self.reference_id + 1, now)
            self.intent = intent
        self.sequence += 1
        table_z = self.table_z if self.table_z is not None else 0.0156
        return Reference(now, self.sequence, self.reference_id, self.c.frame_id, kind, valid,
                         tuple(position), tuple(comparison if comparison is not None else position),
                         table_z, table_z + self.c.carry_height, close, release, self.hand, reason,
                         self.selected.simulated or self.hand.simulated)

    def step(self, now_ns):
        h, s = self.hand, self.selected
        if self.table_z is None and s.valid and fresh(s.stamp_ns, now_ns, self.c.camera_timeout):
            self.table_z = s.center[2] - s.radius_m
        if self.fault:
            return self._reference(now_ns, HOLD, valid=False, reason=self.fault)
        # Echo may lag a newly written opening/closing command. Pmg handles its
        # acknowledgement; ordinary echo latency must not pause target tracking.
        if not h.usable(now_ns, self.c.gripper_timeout, require_echo=False):
            return self._reference(now_ns, HOLD, valid=False, reason="Gripper unavailable or feedback stale")
        if h.holding:
            self.carrying = True
        release_command = h.requested_width_m >= self.c.release_width - 1e-6
        if self.carrying:
            self.releasing = self.releasing or release_command
            if self.releasing and not h.holding and h.width_m >= self.c.release_width - 0.01:
                self.carrying = self.releasing = False
                self.reset_stamp = now_ns
                self.completed_cycles += 1
                return self._reference(now_ns, HOME, reason="Release complete; wait for a new image")
            if not h.holding and not self.releasing:
                self.fault = "Grasp lost before a release request"
                return self._reference(now_ns, HOLD, valid=False, reason=self.fault)
            if self.table_z is None:
                return self._reference(now_ns, HOLD, valid=False, reason="No table height for the drop target")
            drop = (*self.c.drop, self.table_z + self.c.tip_clearance)
            return self._reference(now_ns, DROP, drop, release=not self.releasing)

        commanded_closed = h.requested_width_m <= self.c.close_width + 1e-6
        if commanded_closed and h.width_m < self.c.min_object_width:
            if h.command_id != self.last_missed_command:
                self.reset_stamp = now_ns
                self.last_missed_command = h.command_id
            return self._reference(now_ns, HOME, reason="Missed grasp; wait for a new image")

        ball_valid = (s.valid and s.stamp_ns > self.reset_stamp
                      and fresh(s.stamp_ns, now_ns, self.c.camera_timeout))
        if ball_valid and dist(s.center[:2], self.c.drop) >= self.c.drop_radius:
            point = (s.center[0], s.center[1], self.table_z + self.c.tip_clearance)
            self.last_pick = (point, s.selection_id)
            hand_open = h.width_m >= self.c.grasp_width - 0.01
            # Motion follows the latest observation regardless of finger motion.
            return self._reference(now_ns, PICK, point, comparison=point,
                                   close=hand_open and not commanded_closed,
                                   selection_id=s.selection_id)
        # Occlusion fallback only: never override a new valid observation above.
        if commanded_closed and self.last_pick is not None:
            point, selection_id = self.last_pick
            return self._reference(now_ns, PICK, point, close=False, selection_id=selection_id)
        if s.stamp_ns > self.reset_stamp and not fresh(s.stamp_ns, now_ns, self.c.camera_timeout):
            return self._reference(now_ns, HOLD, valid=False, reason="Selected observation expired")
        return self._reference(now_ns, HOME if self.table_z is not None else HOLD,
                               valid=self.table_z is not None, reason="Waiting for a new confirmed object")


def make_node(config):
    from rclpy.node import Node
    from std_srvs.srv import Trigger
    from . import ros_io

    class PgoalNode(Node):
        def __init__(self):
            super().__init__("pgoal")
            self.policy = Pgoal(config)
            self.pub = self.create_publisher(ros_io.types().Reference, config.reference_topic, 1)
            self.comparison_pub = self.create_publisher(ros_io.types().Reference, config.comparison_topic, 1)
            self.selected_sub = self.create_subscription(ros_io.types().SelectedTarget, config.selected_topic,
                              ros_io.guarded(self, lambda msg: self.policy.update_selected(ros_io.read_selected(msg))), 1)
            self.hand_sub = self.create_subscription(ros_io.types().GripperFeedback, config.hand_feedback_topic,
                              ros_io.guarded(self, lambda msg: self.policy.update_hand(ros_io.read_hand(msg))), 1)
            self.reset_service = self.create_service(Trigger, "~/reset_fault", self.reset_fault)
            self.timer = self.create_timer(1/config.policy_hz, self.tick)

        def reset_fault(self, request, response):
            self.policy.reset_fault()
            response.success = True
            response.message = "Fault reset; current gripper feedback must still be valid"
            return response

        def tick(self):
            reference = self.policy.step(self.get_clock().now().nanoseconds)
            # Only Pmg receives G's original feedback; VMC uses the motion target.
            self.pub.publish(ros_io.write_reference(reference, include_hand=False))
            self.comparison_pub.publish(ros_io.write_reference(reference))

    return PgoalNode()
