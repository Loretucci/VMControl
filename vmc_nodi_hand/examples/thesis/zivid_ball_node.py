# [NEW 13/11/2026]
"""
zivid_ball_node.py - Zivid + YOLO-seg: tennis ball centre in the robot base frame, published on ROS 2.

Pipeline (same as percezione/sfera_presa.py, live mode):
    capture -> YOLO mask -> 3D points -> base frame -> sphere fit -> validity check
    -> geometry_msgs/PoseStamped of the ball centre (frame fr3_link0, metres, identity quaternion)
Nothing is published if the ball is not found or the fit is rejected: H4 keeps the last valid target.

Run from examples/thesis (venv yolo, PC GPU, outside Docker):
    source /opt/ros/humble/setup.bash && source ~/venvs/yolo/bin/activate
    python zivid_ball_node.py --device 0                 # ROS node, live camera
    python zivid_ball_node.py --once                     # one capture, print the result, no ROS
    python zivid_ball_node.py --once --zdf ~/Scrivania/Tesi/percezione/pallina/zdf/p05_pallina.zdf

Only ONE camera node at a time: do not run zivid_target_node.py (ArUco) or Zivid Studio together with this node.
"""

# --- Imports ---
import argparse
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO

# Shared parts of the ArUco camera node (same folder): calibration, camera/zdf source, quaternion
from zivid_target_node import load_calibration, open_source, rotmat_to_quat

# Ball pipeline (package percezione, needs percezione/__init__.py)
from percezione.sfera_presa import frame_to_arrays, process_arrays, DEFAULT_CALIB, DEFAULT_SETTINGS

DEFAULT_WEIGHTS = "~/Scrivania/Tesi/percezione/pallina/yolov8s-seg.pt"   # lab path of the YOLO weights


# --- Parameters ---
def build_parser():
    parser = argparse.ArgumentParser(
        description="Zivid + YOLO-seg: tennis ball centre in robot base frame -> PoseStamped")

    # Camera and calibration (names used by open_source(): zdf, settings)
    parser.add_argument("--calib", default=DEFAULT_CALIB,
                        help="hand-eye result T_B_C (4x4, mm) as .npy (default: calibration of 12/11/2026)")
    parser.add_argument("--settings", default=DEFAULT_SETTINGS,
                        help="capture settings .yml exported from Zivid Studio")
    parser.add_argument("--zdf", default=None,
                        help="optional: work offline on a saved .zdf frame (same frame at every cycle)")

    # YOLO (name used by process_arrays(): device)
    parser.add_argument("--model-weight", default=DEFAULT_WEIGHTS,
                        help="YOLO-seg weights (.pt)")
    parser.add_argument("--device", default="0",
                        help='inference device: "0" = GPU 0, "1" = GPU 1, "cpu" = CPU')

    # ROS
    parser.add_argument("--period", type=float, default=0.5,
                        help="seconds between two captures (the capture itself takes ~0.2-0.3 s)")
    parser.add_argument("--topic", default="/h4/ball_pose",
                        help="output topic (geometry_msgs/PoseStamped, base frame, metres)")
    parser.add_argument("--frame-id", default="fr3_link0",
                        help="frame_id written in the message header (robot base frame)")

    # Test without ROS
    parser.add_argument("--once", action="store_true",
                        help="one capture, print the ball centre and exit (no ROS)")
    return parser


# --- One cycle of the pipeline (used by --once and by the ROS timer) ---
def detect_ball(get_frame, model, args, T_B_C):
    """Capture (or read the .zdf), run the ball pipeline, return (row, centre_B_m).

    centre_B_m: (3,) ball centre in the base frame [m], or None if not found / fit rejected.
    """
    frame = get_frame()                              # live capture or saved .zdf
    xyz, bgr = frame_to_arrays(frame)                # xyz [mm, camera frame] + BGR image
    row, _ = process_arrays(xyz, bgr, "ball", model, args, None, T_B_C, save=False)   # no files written
    if row.get("status") != "ok":
        return row, None
    return row, row["c_fix"] / 1000.0                # mm -> m (MuJoCo, ROS and the VMC work in metres)


# --- ROS 2 node ---
def run_ros_ball(args, T_B_C, get_frame, model):
    """Every args.period seconds: capture, detect the ball, publish its centre.

    Message: geometry_msgs/PoseStamped on args.topic
      header.stamp     = time taken just BEFORE the capture (lets H4 compute the age of the target)
      header.frame_id  = args.frame_id (robot base)
      pose.position    = ball centre in base frame [m]
      pose.orientation = identity (the grasp orientation is chosen by H4)
    """
    # ROS imported lazily: --once works without ROS
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import PoseStamped

    q = rotmat_to_quat(np.eye(3))   # identity quaternion (x, y, z, w) = (0, 0, 0, 1)

    class ZividBallNode(Node):
        def __init__(self):
            super().__init__("zivid_ball_node")
            # depth 1: only the latest ball position matters
            self.pub = self.create_publisher(PoseStamped, args.topic, 1)
            # the capture blocks inside the callback (~0.2-0.5 s): fine, this node does nothing else
            self.timer = self.create_timer(args.period, self.on_timer)
            self.get_logger().info(f"Publishing ball centre on {args.topic} [frame {args.frame_id}] "
                                   f"every {args.period} s")

        def on_timer(self):
            stamp = self.get_clock().now().to_msg()   # before the capture
            t0 = time.perf_counter()

            row, p_B = detect_ball(get_frame, model, args, T_B_C)
            dt = time.perf_counter() - t0
            if p_B is None:
                # not found / few points / bad fit: publish nothing, H4 keeps the last valid target
                self.get_logger().warn(f"ball not published: {row.get('status')}   cycle = {dt:.3f} s",
                                       throttle_duration_sec=2.0)
                return

            msg = PoseStamped()
            msg.header.stamp = stamp
            msg.header.frame_id = args.frame_id
            msg.pose.position.x = float(p_B[0])
            msg.pose.position.y = float(p_B[1])
            msg.pose.position.z = float(p_B[2])
            msg.pose.orientation.x = float(q[0])
            msg.pose.orientation.y = float(q[1])
            msg.pose.orientation.z = float(q[2])
            msg.pose.orientation.w = float(q[3])
            self.pub.publish(msg)

            self.get_logger().info(f"ball centre p_B [m] = {np.round(p_B, 4)}   conf {row['conf']:.2f}   "
                                   f"RMS {row['rms_fix']:.2f} mm   cycle = {dt:.3f} s")

    rclpy.init()
    node = ZividBallNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


# --- Main ---
def main():
    args = build_parser().parse_args()
    np.set_printoptions(precision=4, suppress=True)

    # Calibration (camera -> base, mm) and source (live camera, or saved .zdf with --zdf)
    T_B_C = load_calibration(args.calib)
    app, camera, get_frame = open_source(args)   # keep app/camera referenced: the connection stays open

    # YOLO loaded once; a first prediction on a black image moves the slow start-up out of the loop
    model = YOLO(str(Path(args.model_weight).expanduser()))
    model.predict(np.zeros((1024, 1224, 3), dtype=np.uint8), device=args.device, verbose=False)
    print(f"YOLO loaded from {args.model_weight} on device {args.device}")

    # Test without ROS: one capture, print, exit
    if args.once:
        row, p_B = detect_ball(get_frame, model, args, T_B_C)
        print(f"\nstatus: {row.get('status')}")
        if p_B is not None:
            print(f"ball centre p_B [m] = {p_B}")
        return

    run_ros_ball(args, T_B_C, get_frame, model)


if __name__ == "__main__":
    main()
