# [NEW 24/11/2026] Node "camera" of the node architecture (claude/20_architettura_a_nodi.md, chat 3, tasks 1-2)
"""
camera_node.py - Zivid + YOLO-seg: balls seen by the camera, published at EVERY capture (also when nothing is seen).

One process, two threads (+ the ROS spin in the main thread):
    acquisition thread : capture (Zivid) -> xyz + BGR arrays -> slot of length 1 (only the LATEST frame is kept)
    perception thread  : takes the latest frame -> YOLO -> 3D points -> sphere fit -> TEMPORARY camera_offset patch
                         -> publishes the list of balls on /perception/balls
While YOLO and the fit work on one frame, the next one is already being captured. If perception is slower than the
camera, old frames are overwritten (counted as "dropped"): the published balls are always the most recent ones.

Output (until the vmc_msgs package exists, test version with a standard message):
    /perception/balls   geometry_msgs/PoseArray, RELIABLE, VOLATILE, depth 1, at EVERY capture
        header.stamp    = time taken just BEFORE the capture (not the publication time)
        header.frame_id = fr3_link0
        poses           = ball centres in the base frame [m] (identity orientation); EMPTY list = "I see nothing"
                          (no detection, < 50 points, bad fit): an event, never a silence
    Confidence, free radius and fit RMS are only logged for now (they go into Ball when vmc_msgs exists).
    Optional, for H5 on the branch antonio: --legacy-topic /h4/ball_pose publishes the old PoseStamped, only when a
    ball is found and WITHOUT the camera_offset patch (H5 subtracts it itself in _ball_cb).

Run from examples/thesis (venv yolo, PC GPU, outside Docker):
    source /opt/ros/humble/setup.bash && source ~/venvs/yolo/bin/activate
    python3 nodes/camera_node.py --device 0                       # ROS node, live camera
    python3 nodes/camera_node.py --once                           # one capture, print the balls, no ROS
    python3 nodes/camera_node.py --once --zdf ~/Scrivania/Tesi/percezione/pallina/zdf/p05_pallina.zdf
    ros2 topic echo /perception/balls                             # other terminal

Only ONE camera application at a time (not with zivid_ball_node.py, zivid_target_node.py or Zivid Studio).
"""

# --- Imports ---
import argparse
import sys
import threading
import time
from pathlib import Path

import numpy as np

# The shared modules are in examples/thesis (parent folder of nodes/)
THESIS_DIR = Path(__file__).resolve().parents[1]
if str(THESIS_DIR) not in sys.path:
    sys.path.insert(0, str(THESIS_DIR))

DEFAULT_WEIGHTS = "~/Scrivania/Tesi/percezione/pallina/yolov8s-seg.pt"   # lab path of the YOLO weights
DEFAULT_CAMERA_OFFSET = [0.0086, 0.0030, 0.0182]                          # same default as H5 (touch test 16/11)


# --- Parameters ---
def build_parser():
    # Defaults of the calibration and settings paths: same as sfera_presa.py (imported later, it needs cv2/YOLO)
    parser = argparse.ArgumentParser(description="Node camera: balls seen by the Zivid, published at every capture")

    # Camera and calibration (names used by open_source(): zdf, settings)
    parser.add_argument("--calib", default=None,
                        help="hand-eye result T_B_C (4x4, mm) as .npy (default: DEFAULT_CALIB of sfera_presa.py, 12/11)")
    parser.add_argument("--settings", default=None,
                        help="capture settings .yml exported from Zivid Studio (default: DEFAULT_SETTINGS of sfera_presa.py)")
    parser.add_argument("--zdf", default=None,
                        help="optional: work offline on a saved .zdf frame (same frame at every capture)")

    # YOLO (name used by process_arrays(): device)
    parser.add_argument("--model-weight", default=DEFAULT_WEIGHTS, help="YOLO-seg weights (.pt)")
    parser.add_argument("--device", default="0", help='inference device: "0" = GPU 0, "1" = GPU 1, "cpu" = CPU')

    # Timing
    parser.add_argument("--period", type=float, default=0.2,
                        help="minimum time between the START of two captures (s); 0 = capture as fast as possible. "
                             "The capture itself takes ~0.2-0.3 s")

    # TEMPORARY PATCH (moved here from H5 --camera-offset)
    parser.add_argument("--camera-offset", type=float, nargs=3, default=DEFAULT_CAMERA_OFFSET,
                        metavar=("DX", "DY", "DZ"),
                        help="TEMPORARY PATCH, NOT A DESIGN PARAMETER: camera calibration error (m, base frame), "
                             "SUBTRACTED from every ball centre published on --topic. Default = H5 (touch test of "
                             "16/11 at ONE point). Set 0 0 0 after a new calibration / touch test.")

    # ROS
    parser.add_argument("--topic", default="/perception/balls",
                        help="output topic (geometry_msgs/PoseArray for now, base frame, metres)")
    parser.add_argument("--frame-id", default="fr3_link0", help="frame_id of the header (robot base frame)")
    parser.add_argument("--legacy-topic", default="",
                        help="also publish the old PoseStamped for H5 (e.g. /h4/ball_pose): only when a ball is "
                             "found, WITHOUT the camera_offset patch (H5 subtracts it). Empty = off")

    # Test without ROS
    parser.add_argument("--once", action="store_true", help="one capture, print the balls and exit (no ROS)")
    return parser


# --- Queue of length 1 between the two threads ---
class LatestFrame:
    """Holds only the most recent item: put() overwrites (and counts the dropped one), get() waits for a new item."""

    def __init__(self):
        self._cond = threading.Condition()
        self._item = None
        self.dropped = 0

    def put(self, item):
        with self._cond:
            if self._item is not None:
                self.dropped += 1                  # perception was busy: the older frame is never processed
            self._item = item
            self._cond.notify()

    def get(self, stop_event, timeout=0.5):
        """Next item, or None if stop_event is set while waiting."""
        with self._cond:
            while self._item is None:
                if stop_event.is_set():
                    return None
                self._cond.wait(timeout)
            item, self._item = self._item, None
            return item


# --- The two loops (no ROS inside: they get callables, so they can be tested alone) ---
def acquisition_loop(grab, slot, stop_event, period, now_stamp, log):
    """grab() -> (xyz, bgr) arrays of one capture. Every item put in the slot: (stamp, t_capture_s, xyz, bgr)."""
    while not stop_event.is_set():
        t0 = time.perf_counter()
        stamp = now_stamp()                         # just BEFORE the capture
        try:
            xyz, bgr = grab()
        except Exception as exc:                    # camera error: log, wait a bit, try again (the node stays alive)
            log("error", f"capture failed: {exc}")
            stop_event.wait(0.5)
            continue
        slot.put((stamp, time.perf_counter() - t0, xyz, bgr))
        rest = period - (time.perf_counter() - t0)
        if rest > 0.0:
            stop_event.wait(rest)


def perception_loop(slot, stop_event, perceive, publish, log):
    """perceive(xyz, bgr) -> (balls, row); publish(stamp, balls, row, timing) is called at EVERY frame (also empty)."""
    while not stop_event.is_set():
        item = slot.get(stop_event)
        if item is None:
            continue
        stamp, t_capture, xyz, bgr = item
        t0 = time.perf_counter()
        try:
            balls, row = perceive(xyz, bgr)
        except Exception as exc:                    # never stay silent: an exception is published as "nothing seen"
            log("error", f"perception failed: {exc}")
            balls, row = [], {"status": f"error: {exc}"}
        try:
            publish(stamp, balls, row, (t_capture, time.perf_counter() - t0, slot.dropped))
        except Exception as exc:
            log("error", f"publish failed: {exc}")


def make_perceive(process_arrays, model, args, T_B_C, camera_offset):
    """Wrap the ball pipeline: returns perceive(xyz, bgr) -> (list of balls, row of sfera_presa)."""
    def perceive(xyz, bgr):
        row, _ = process_arrays(xyz, bgr, "ball", model, args, None, T_B_C, save=False)   # no files written
        if row.get("status") != "ok":
            return [], row                          # no detection / few points / bad fit -> EMPTY list
        centre = row["c_fix"] / 1000.0 - camera_offset          # mm -> m, then the TEMPORARY PATCH
        ball = {"center": centre, "radius": row["r_free"] / 1000.0, "confidence": float(row["conf"]),
                "fit_rms": row["rms_fix"] / 1000.0, "valid": True}
        return [ball], row                          # one ball for now (best detection); task 3: all of them
    return perceive


# --- ROS 2 node ---
def run_ros(args, grab, perceive, camera_offset):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
    from geometry_msgs.msg import Pose, PoseArray, PoseStamped

    class CameraNode(Node):
        def __init__(self):
            super().__init__("camera")
            qos = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                             reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)
            self.pub = self.create_publisher(PoseArray, args.topic, qos)
            self.legacy_pub = self.create_publisher(PoseStamped, args.legacy_topic, 1) if args.legacy_topic else None
            self.n_frames = 0
            self.get_logger().info(f"Publishing balls on {args.topic} [frame {args.frame_id}] at every capture, "
                                   f"period {args.period} s (two threads: acquisition + perception)")
            if np.any(camera_offset != 0.0):
                self.get_logger().warn(f"TEMPORARY PATCH: camera offset {np.round(1000 * camera_offset, 1)} mm "
                                       f"subtracted from every ball (--camera-offset 0 0 0 to disable)")
            if self.legacy_pub is not None:
                self.get_logger().info(f"Legacy PoseStamped for H5 on {args.legacy_topic} (without the patch)")

        def log(self, level, text):
            getattr(self.get_logger(), level)(text)

        def publish(self, stamp, balls, row, timing):
            t_capture, t_perception, dropped = timing
            msg = PoseArray()
            msg.header.stamp = stamp
            msg.header.frame_id = args.frame_id
            for b in balls:
                p = Pose()
                p.position.x, p.position.y, p.position.z = (float(v) for v in b["center"])
                p.orientation.w = 1.0
                msg.poses.append(p)
            self.pub.publish(msg)                   # ALWAYS, also with an empty list
            self.n_frames += 1

            if balls:
                b = balls[0]
                if self.legacy_pub is not None:     # old interface for H5: raw centre (H5 applies the patch)
                    raw = b["center"] + camera_offset
                    leg = PoseStamped()
                    leg.header = msg.header
                    leg.pose.position.x, leg.pose.position.y, leg.pose.position.z = (float(v) for v in raw)
                    leg.pose.orientation.w = 1.0
                    self.legacy_pub.publish(leg)
                self.get_logger().info(
                    f"{len(balls)} ball | centre [m] {np.round(b['center'], 4)} conf {b['confidence']:.2f} "
                    f"r {1000 * b['radius']:.1f} mm RMS {1000 * b['fit_rms']:.2f} mm | capture {t_capture:.3f} s "
                    f"perception {t_perception:.3f} s dropped {dropped}", throttle_duration_sec=1.0)
            else:
                self.get_logger().warn(
                    f"0 balls ({row.get('status')}) | capture {t_capture:.3f} s perception {t_perception:.3f} s "
                    f"dropped {dropped}", throttle_duration_sec=1.0)

    rclpy.init()
    node = CameraNode()
    stop_event = threading.Event()
    slot = LatestFrame()
    threads = [
        threading.Thread(target=acquisition_loop, name="acquisition", daemon=True,
                         args=(grab, slot, stop_event, args.period, lambda: node.get_clock().now().to_msg(),
                               node.log)),
        threading.Thread(target=perception_loop, name="perception", daemon=True,
                         args=(slot, stop_event, perceive, node.publish, node.log)),
    ]
    for t in threads:
        t.start()
    try:
        rclpy.spin(node)                            # main thread: ROS (nothing to receive, keeps the node alive)
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        for t in threads:
            t.join(timeout=2.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


# --- Main ---
def main():
    args = build_parser().parse_args()
    np.set_printoptions(precision=4, suppress=True)

    # Heavy imports here (Zivid SDK, cv2, YOLO): --help works without them
    from ultralytics import YOLO
    from zivid_target_node import load_calibration, open_source
    from percezione.sfera_presa import frame_to_arrays, process_arrays, DEFAULT_CALIB, DEFAULT_SETTINGS
    args.calib = args.calib or DEFAULT_CALIB
    args.settings = args.settings or DEFAULT_SETTINGS
    camera_offset = np.asarray(args.camera_offset, dtype=float)

    # Calibration (camera -> base, mm) and source (live camera, or saved .zdf with --zdf)
    T_B_C = load_calibration(args.calib)
    app, camera, get_frame = open_source(args)      # keep app/camera referenced: the connection stays open

    def grab():
        """One capture -> numpy arrays. Done in the acquisition thread: the Zivid objects never leave it."""
        return frame_to_arrays(get_frame())

    # YOLO loaded once; a first prediction on a black image moves the slow start-up out of the loop
    model = YOLO(str(Path(args.model_weight).expanduser()))
    model.predict(np.zeros((1024, 1224, 3), dtype=np.uint8), device=args.device, verbose=False)
    print(f"YOLO loaded from {args.model_weight} on device {args.device}")

    perceive = make_perceive(process_arrays, model, args, T_B_C, camera_offset)

    if args.once:                                   # test without ROS and without threads
        xyz, bgr = grab()
        balls, row = perceive(xyz, bgr)
        print(f"\nstatus: {row.get('status')}   balls: {len(balls)}")
        if np.any(camera_offset != 0.0):
            print(f"TEMPORARY PATCH: camera offset {np.round(1000 * camera_offset, 1)} mm subtracted")
        for b in balls:
            print(f"centre [m] {b['center']}  conf {b['confidence']:.2f}  r {1000 * b['radius']:.1f} mm  "
                  f"RMS {1000 * b['fit_rms']:.2f} mm")
        return

    run_ros(args, grab, perceive, camera_offset)


if __name__ == "__main__":
    main()
