"""Pmc: choose one confirmed object from the complete detection batch."""

from dataclasses import replace
from math import dist, isfinite

from .config import Config
from .contracts import Detections, SelectedTarget, fresh, vector


class Pmc:
    def __init__(self, config: Config):
        self.c = config
        self.candidate = None
        self.selected = SelectedTarget(frame_id=config.frame_id)
        self.last_sequence = -1
        self.last_stamp = 0
        self.next_id = 1

    def update(self, batch: Detections):
        if batch.frame_id != self.c.frame_id or batch.stamp_ns <= self.last_stamp:
            return
        if batch.sequence <= self.last_sequence:
            self.candidate = None  # A camera process may restart its sequence counter.
        self.last_sequence, self.last_stamp = batch.sequence, batch.stamp_ns
        eligible = []
        for item in batch.objects if batch.valid else ():
            try:
                p = vector(item.center)
            except (TypeError, ValueError):
                continue
            if (not isfinite(item.confidence) or not self.c.min_confidence <= item.confidence <= 1
                    or not isfinite(item.radius_m) or item.radius_m <= 0):
                continue
            if any(p[i] < self.c.workspace[2*i] or p[i] > self.c.workspace[2*i+1] for i in range(3)):
                continue
            if dist(p[:2], self.c.drop) < self.c.drop_radius:
                continue
            eligible.append(item)
        if not eligible:
            self.candidate = None
            return
        # Keep the same visible object when confidence ordering changes.
        match_radius = max(3 * self.c.confirm_tol, self.c.reopen_tol)
        matches = [d for d in eligible if self.selected.valid
                   and dist(d.center, self.selected.center) < match_radius]
        chosen = (min(matches, key=lambda d: dist(d.center, self.selected.center))
                  if matches else max(eligible, key=lambda d: d.confidence))
        confirmed = self.candidate is not None and dist(chosen.center, self.candidate.center) < self.c.confirm_tol
        self.candidate = chosen
        if not confirmed:
            return
        same_object = self.selected.valid and dist(chosen.center, self.selected.center) < match_radius
        selection_id = self.selected.selection_id if same_object else max(self.next_id, batch.stamp_ns)
        if not same_object:
            self.next_id = selection_id + 1
        self.selected = SelectedTarget(batch.stamp_ns, batch.sequence, selection_id, batch.frame_id,
                                       vector(chosen.center), float(chosen.confidence), float(chosen.radius_m), True, "", batch.simulated)

    def snapshot(self, now_ns: int):
        if not fresh(self.selected.stamp_ns, now_ns, self.c.camera_timeout):
            return replace(self.selected, valid=False, reason="No recent confirmed object")
        return self.selected


def make_node(config):
    from rclpy.node import Node
    from . import ros_io

    class PmcNode(Node):
        def __init__(self):
            super().__init__("pmc")
            self.policy = Pmc(config)
            self.pub = self.create_publisher(ros_io.types().SelectedTarget, config.selected_topic, 1)
            self.sub = self.create_subscription(ros_io.types().DetectionArray, config.detections_topic,
                                                ros_io.guarded(self, lambda msg: self.policy.update(ros_io.read_detections(msg))), 1)
            self.timer = self.create_timer(1/config.policy_hz, self.tick)

        def tick(self):
            self.pub.publish(ros_io.write_selected(self.policy.snapshot(self.get_clock().now().nanoseconds)))

    return PmcNode()
