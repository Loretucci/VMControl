"""Pmg: aperture requests from reference errors and Pgoal-forwarded hand state.

There is deliberately no G -> Pmg subscription. Waiting and retries are timer
driven; no callback waits for fingers to finish moving.
"""

from dataclasses import replace
from math import dist

from .config import Config
from .contracts import DROP, PICK, HandCommand, fresh


class Pmg:
    def __init__(self, config: Config):
        self.c = config
        self.reference = None
        self.kinematics = None
        self.closing = False
        self.releasing = False
        self.closing_since = 0
        self.last_reference_id = None
        self.last_command = None
        self.last_send_ns = 0
        self.next_command_id = 1
        self.fault = ""

    def update_reference(self, reference):
        if (reference.frame_id == self.c.frame_id and
                (self.reference is None or reference.stamp_ns >= self.reference.stamp_ns)):
            self.reference = reference

    def update_kinematics(self, kinematics):
        if (kinematics.frame_id == self.c.frame_id and
                (self.kinematics is None or kinematics.stamp_ns >= self.kinematics.stamp_ns)):
            self.kinematics = kinematics

    def step(self, now_ns):
        r, k = self.reference, self.kinematics
        if r is None or k is None:
            return None
        if (not r.valid or not k.robot_valid or not k.reference_valid
                or not fresh(r.stamp_ns, now_ns, self.c.reference_timeout)
                or not fresh(k.stamp_ns, now_ns, self.c.state_timeout)
                or r.reference_id != k.reference_id
                or not r.hand.usable(now_ns, self.c.gripper_timeout)):
            return None
        h = r.hand
        if r.reference_id != self.last_reference_id:
            # A new selected position/ID does not restart the same hand action
            # or its timeout. Changing PICK/DROP intent can clear the latch.
            self.closing = self.closing and r.kind == PICK
            self.releasing = self.releasing and r.kind == DROP
            self.last_reference_id = r.reference_id
        # Recover the local closing latch from G after a short unavailable sample
        # or an orchestrator restart; do not reopen a partly closed grasp.
        if r.kind == PICK and h.requested_width_m <= self.c.close_width + 1e-6 and not self.closing:
            self.closing = True
            self.closing_since = now_ns
        xy = dist(k.fingertips[:2], r.comparison[:2])
        z = abs(k.fingertips[2] - r.comparison[2])
        slow = k.tcp_speed < self.c.close_speed
        width, stop, reason = self.c.grasp_width, False, "Empty hand opening"

        if h.holding:
            self.closing = False
            if r.kind == DROP and r.allow_release and xy < self.c.drop_tol and z < self.c.drop_tol and slow:
                self.releasing = True
            width = self.c.release_width if self.releasing else self.c.close_width
            reason = "Release at drop target" if self.releasing else "Maintain grasp"
        elif self.releasing or (r.kind == DROP and h.requested_width_m >= self.c.release_width - 1e-6):
            width, reason = self.c.release_width, "Complete the opening"
        elif self.closing:
            width, reason = self.c.close_width, "Complete the grasp"
            if h.width_m < self.c.min_object_width:
                self.closing = False
                width, reason = self.c.grasp_width, "Closed on nothing"
            elif now_ns - self.closing_since > self.c.close_timeout * 1e9:
                self.closing = False
                self.fault = "Grasp confirmation timed out"
                stop, reason = True, self.fault
            elif xy > self.c.reopen_tol and h.width_m >= self.c.grasp_width - 0.01:
                self.closing = False
                width, reason = self.c.grasp_width, "Moved away before closing"
        elif r.kind == PICK and r.allow_close and xy < self.c.close_tol and z < self.c.close_tol and slow:
            self.closing = True
            self.closing_since = now_ns
            width, reason = self.c.close_width, "Close at pick target"

        if self.fault:
            stop, reason = True, self.fault
        previous = self.last_command
        payload_changed = (previous is None or previous.width_m != width or previous.stop != stop
                           or previous.reference_id != r.reference_id)
        if payload_changed:
            self.next_command_id = max(self.next_command_id, now_ns)
            command = HandCommand(now_ns, self.next_command_id, r.reference_id, width,
                                  self.c.force_setting, stop, reason, r.simulated or k.simulated)
            self.next_command_id += 1
            self.last_command = command
        else:
            command = previous
            acknowledged = h.command_id == command.command_id and h.echo_ok
            if acknowledged or now_ns - self.last_send_ns < self.c.command_retry * 1e9:
                return None
            command = replace(command, stamp_ns=now_ns)
            self.last_command = command
        self.last_send_ns = now_ns
        return command


def make_node(config):
    from rclpy.node import Node
    from std_srvs.srv import Trigger
    from . import ros_io

    class PmgNode(Node):
        def __init__(self):
            super().__init__("pmg")
            self.policy = Pmg(config)
            self.pub = self.create_publisher(ros_io.types().GripperCommand, config.hand_command_topic, 1)
            self.reference_sub = self.create_subscription(ros_io.types().Reference, config.comparison_topic,
                                ros_io.guarded(self, lambda msg: self.policy.update_reference(ros_io.read_reference(msg))), 1)
            self.kinematics_sub = self.create_subscription(ros_io.types().VmcKinematics, config.kinematics_topic,
                                ros_io.guarded(self, lambda msg: self.policy.update_kinematics(ros_io.read_kinematics(msg))), 1)
            self.reset_service = self.create_service(Trigger, "~/reset_fault", self.reset_fault)
            self.timer = self.create_timer(1/config.policy_hz, self.tick)

        def tick(self):
            command = self.policy.step(self.get_clock().now().nanoseconds)
            if command is not None:
                self.pub.publish(ros_io.write_command(command, config.frame_id))

        def reset_fault(self, request, response):
            self.policy.fault = ""
            self.policy.closing = self.policy.releasing = False
            self.policy.last_command = None
            response.success = True
            response.message = "Pmg fault reset; the gripper must still be available"
            return response

    return PmgNode()
