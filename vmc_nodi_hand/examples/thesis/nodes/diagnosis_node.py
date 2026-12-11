#!/usr/bin/env python3
"""[NEW 25/11/2026] ROS 2 node diagnosis (node architecture, card 20; step 7 of the migration).

The ONLY node with a timer (project rule 3): it watches the streams and reports, nobody reacts yet (only log).

  sub /perception/balls              geometry_msgs/PoseArray (prov.)   camera   QoS SLOW (R, V, 1)
  sub /gripper/state                 std_msgs/Float32MultiArray (prov.) gripper QoS SLOW (R, V, 1)
  sub /robot1/franka/joint_states    sensor_msgs/JointState            FR3      BEST_EFFORT, depth 1, minimal callback
  pub /diagnostics                   diagnostic_msgs/DiagnosticArray   -> log / rosbag   QoS EVENT (R, V, 10)

Every --period seconds, for each stream (window = last period):
  camera        rate [Hz], share of EMPTY captures, age of the last message          WARN rate < --camera-min-hz
  gripper       rate [Hz], state, age, FAULT                                          ERROR on FAULT (state 255)
  joint_states  rate [Hz], LARGEST GAP between two states, age of the last one       WARN gap > --js-gap-warn (30 ms),
                (the "robot a scatti" of 23/11 was latency)                           ERROR gap > --js-gap-error (100 ms:
                                                                                      the torque controller zeroes the torques)
  any stream    never received -> WARN "waiting"; silent for more than --stale (s) -> ERROR "stopped"
Log: one line per stream when its LEVEL changes, a summary line every --log-every periods.
Clock: the node's ROS clock (system time in lab; SIMULATED time with use_sim_time:=true, where joint_states do not
exist: --streams camera gripper).

Run:  python3 nodes/diagnosis_node.py                                                   (lab)
      python3 nodes/diagnosis_node.py --streams camera gripper --ros-args -p use_sim_time:=true   (simulation)
"""

from pathlib import Path
import argparse
import sys

THESIS_DIR = Path(__file__).resolve().parents[1]
if str(THESIS_DIR) not in sys.path:
    sys.path.insert(0, str(THESIS_DIR))

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.utilities import remove_ros_args
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import PoseArray
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32MultiArray

from nodes.interfaces import EVENT, SLOW, STATE_NAMES, GripperState, gripper_state_from_array, qos, ros_now

OK, WARN, ERROR = 0, 1, 2
LEVEL_NAMES = {OK: "OK", WARN: "WARN", ERROR: "ERROR"}
STREAMS = ("camera", "gripper", "joint_states")


def add_args(p):
    p.add_argument("--streams", nargs="+", choices=STREAMS, default=list(STREAMS))
    p.add_argument("--balls-topic", default="/perception/balls")
    p.add_argument("--gripper-state-topic", default="/gripper/state")
    p.add_argument("--joint-states-topic", default="/robot1/franka/joint_states")
    p.add_argument("--period", type=float, default=1.0, help="Evaluation window (s)")
    p.add_argument("--log-every", type=int, default=10, help="Summary line every this many periods")
    p.add_argument("--stale", type=float, default=2.0, help="A stream silent longer than this (s) is ERROR")
    p.add_argument("--camera-min-hz", type=float, default=1.0)
    p.add_argument("--gripper-min-hz", type=float, default=5.0)
    p.add_argument("--js-min-hz", type=float, default=900.0)
    p.add_argument("--js-gap-warn", type=float, default=0.030, help="joint_states gap for WARN (s)")
    p.add_argument("--js-gap-error", type=float, default=0.100, help="joint_states gap for ERROR (s)")
    return p


class Stream:
    """Arrival statistics of one topic over the current window (callbacks only append the arrival time)."""

    def __init__(self, name):
        self.name = name
        self.n = 0                 # messages in the window
        self.n_total = 0
        self.last = None           # arrival time of the last message
        self.max_gap = 0.0         # largest gap between two messages in the window
        self.level = None          # last level logged
        self.extra = {}            # stream-specific values of the window

    def arrived(self, t):
        if self.last is not None:
            self.max_gap = max(self.max_gap, t - self.last)
        self.last = t
        self.n += 1
        self.n_total += 1

    def reset_window(self):
        self.n, self.max_gap = 0, 0.0


class DiagnosisNode(Node):
    def __init__(self, args):
        super().__init__("diagnosis")
        self.args = args
        self.streams = {name: Stream(name) for name in args.streams}
        self.n_empty = 0           # empty camera captures in the window
        self.hand = None           # last GripperState
        self.n_periods = 0
        self.t_window = None
        self.pub = self.create_publisher(DiagnosticArray, "/diagnostics", qos(EVENT))
        if "camera" in self.streams:
            self.create_subscription(PoseArray, args.balls_topic, self._balls_cb, qos(SLOW))
        if "gripper" in self.streams:
            self.create_subscription(Float32MultiArray, args.gripper_state_topic, self._hand_cb, qos(SLOW))
        if "joint_states" in self.streams:
            self.create_subscription(JointState, args.joint_states_topic, self._js_cb,
                                     QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                                                reliability=ReliabilityPolicy.BEST_EFFORT))
        self.create_timer(args.period, self._tick)
        self.get_logger().info(f"diagnosis: {', '.join(args.streams)} every {args.period} s (only log, nobody reacts)")

    # --- callbacks: minimal (arrival time + what the window needs) ---
    def _balls_cb(self, msg):
        try:
            self.streams["camera"].arrived(ros_now(self))
            if len(msg.poses) == 0:
                self.n_empty += 1
        except Exception as e:
            self.get_logger().error(f"/perception/balls: {e}")

    def _hand_cb(self, msg):
        try:
            t = ros_now(self)
            self.streams["gripper"].arrived(t)
            self.hand = gripper_state_from_array(msg.data, t)
        except Exception as e:
            self.get_logger().error(f"/gripper/state: {e}")

    def _js_cb(self, msg):
        self.streams["joint_states"].arrived(ros_now(self))

    # --- evaluation every period ---
    def _evaluate(self, s, now, dt):
        """(level, message, values) of one stream over the window."""
        a = self.args
        if s.last is None:
            return WARN, "waiting (never received)", {}
        age = now - s.last
        rate = s.n / dt if dt > 0 else 0.0
        values = {"rate_hz": f"{rate:.1f}", "age_s": f"{age:.3f}", "max_gap_s": f"{s.max_gap:.4f}",
                  "total": str(s.n_total)}
        if age > a.stale:
            return ERROR, f"stopped: nothing for {age:.1f} s", values
        level, msg = OK, f"{rate:.1f} Hz"
        if s.name == "camera":
            empty = self.n_empty / s.n if s.n else 0.0
            values["empty_share"] = f"{empty:.2f}"
            msg += f", {100 * empty:.0f}% empty"
            if rate < a.camera_min_hz:
                level, msg = WARN, msg + f" (< {a.camera_min_hz} Hz)"
        elif s.name == "gripper":
            st = self.hand.state if self.hand is not None else None
            values.update(state=STATE_NAMES.get(st, str(st)), width_m=f"{self.hand.width:.4f}" if self.hand else "-",
                          current=str(self.hand.current) if self.hand else "-")
            msg += f", {STATE_NAMES.get(st, st)}"
            if st == GripperState.FAULT:
                level, msg = ERROR, msg + " (FAULT)"
            elif rate < a.gripper_min_hz:
                level, msg = WARN, msg + f" (< {a.gripper_min_hz} Hz)"
        elif s.name == "joint_states":
            msg += f", max gap {1000 * s.max_gap:.1f} ms"
            if s.max_gap > a.js_gap_error:
                level, msg = ERROR, msg + f" (> {1000 * a.js_gap_error:.0f} ms: torques zeroed by the controller)"
            elif s.max_gap > a.js_gap_warn or rate < a.js_min_hz:
                level, msg = WARN, msg + " (latency: robot a scatti?)"
        return level, msg, values

    def _tick(self):
        try:
            now = ros_now(self)
            if self.t_window is None:
                self.t_window = now
                return
            dt = now - self.t_window
            if dt <= 0:                                   # simulated time not running yet
                return
            self.t_window = now
            self.n_periods += 1
            arr = DiagnosticArray()
            arr.header.stamp = self.get_clock().now().to_msg()
            summary = []
            for s in self.streams.values():
                level, msg, values = self._evaluate(s, now, dt)
                st = DiagnosticStatus()
                st.level = (DiagnosticStatus.OK, DiagnosticStatus.WARN, DiagnosticStatus.ERROR)[level]
                st.name, st.message, st.hardware_id = f"pick_place/{s.name}", msg, s.name
                st.values = [KeyValue(key=k, value=v) for k, v in values.items()]
                arr.status.append(st)
                if level != s.level:                      # log only the changes of level
                    # [NEW 25/11/2026] one call site per severity: rclpy refuses to change the severity of a call site
                    text = f"{s.name}: {LEVEL_NAMES[level]} - {msg}"
                    if level == ERROR:
                        self.get_logger().error(text)
                    elif level == WARN:
                        self.get_logger().warning(text)
                    else:
                        self.get_logger().info(text)
                    s.level = level
                summary.append(f"{s.name} {LEVEL_NAMES[level]} {msg}")
                s.reset_window()
            self.n_empty = 0
            self.pub.publish(arr)
            if self.n_periods % self.args.log_every == 0:
                self.get_logger().info("summary | " + " | ".join(summary))
        except Exception as e:
            self.get_logger().error(f"tick: {e}")


def main():
    args = add_args(argparse.ArgumentParser(description="diagnosis node")).parse_args(remove_ros_args(sys.argv)[1:])
    rclpy.init(args=sys.argv)
    node = DiagnosisNode(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
