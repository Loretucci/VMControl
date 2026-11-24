#!/usr/bin/env python3
"""Camera process: C1 on the main thread, C2 on one worker thread.

The mailbox retains at most one unprocessed capture. Acquisition owns the Zivid
SDK; perception receives copied NumPy arrays, not a concurrently accessed frame.
"""

import argparse
from queue import Empty, Full, Queue
import threading
import time

from architecture.config import load_config
from architecture.contracts import Detection, Detections
from sfera_presa import DEFAULT_CALIB, DEFAULT_SETTINGS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--calib", default=DEFAULT_CALIB)
    parser.add_argument("--settings", default=DEFAULT_SETTINGS)
    parser.add_argument("--zdf", help="Offline recording, for simulation/replay only")
    parser.add_argument("--model-weight", default="~/Scrivania/Tesi/percezione/pallina/yolov8s-seg.pt")
    parser.add_argument("--device", default="0")
    parser.add_argument("--classes", type=int, nargs="+", default=[49])
    parser.add_argument("--period", type=float, default=0.5)
    parser.add_argument("--duration", type=float, default=0.)
    parser.add_argument("--mock", action="store_true", help="Publish synthetic detections without a camera or YOLO")
    parser.add_argument("--mock-center", type=float, nargs=3, action="append")
    args, ros_args = parser.parse_known_args()
    if args.period <= 0:
        parser.error("--period must be positive")
    config = load_config(args.config)
    import rclpy
    from architecture import ros_io

    ros_io.types()
    rclpy.init(args=ros_args)
    node = rclpy.create_node("camera")
    publisher = node.create_publisher(ros_io.types().DetectionArray, config.detections_topic, 1)
    stop = threading.Event()
    mailbox = Queue(maxsize=1)
    errors = []

    def processing():
        try:
            if not args.mock:
                from architecture.perception import Perception, checked_calibration
                perception = Perception(args.model_weight, args.device, checked_calibration(args.calib),
                                        config.ball_radius, args.classes, config.min_confidence)
            while not stop.is_set():
                try:
                    sequence, stamp_ns, payload = mailbox.get(timeout=0.1)
                except Empty:
                    continue
                try:
                    if args.mock:
                        centers = args.mock_center or [(0.627, 0.085, 0.0486)]
                        objects = tuple(Detection(tuple(center), 0.95, config.ball_radius, i)
                                        for i, center in enumerate(centers))
                    else:
                        objects = perception.process(*payload)
                    snapshot = Detections(stamp_ns, sequence, config.frame_id, objects,
                                          simulated=args.mock or args.zdf is not None)
                except (ValueError, RuntimeError) as exc:
                    snapshot = Detections(stamp_ns, sequence, config.frame_id, valid=False, reason=str(exc))
                    node.get_logger().warning(f"Rejected frame: {exc}", throttle_duration_sec=2.)
                publisher.publish(ros_io.write_detections(snapshot))
        except Exception as exc:
            errors.append(exc)
            stop.set()

    worker = threading.Thread(target=processing, name="C2-perception", daemon=True)
    camera = app = None
    try:
        if not args.mock:
            from architecture.perception import open_source
            from sfera_presa import frame_to_arrays
            app, camera, capture = open_source(args)
        worker.start()
        start, sequence = time.monotonic(), 0
        while rclpy.ok() and not stop.is_set() and (args.duration <= 0 or time.monotonic()-start < args.duration):
            cycle_start = time.monotonic()
            # Preserve acquisition time rather than inference completion time.
            stamp_ns = node.get_clock().now().nanoseconds
            payload = None if args.mock else frame_to_arrays(capture())
            sequence += 1
            try:
                mailbox.put_nowait((sequence, stamp_ns, payload))
            except Full:
                try:
                    mailbox.get_nowait()
                except Empty:
                    pass
                mailbox.put_nowait((sequence, stamp_ns, payload))
            stop.wait(max(0., args.period-(time.monotonic()-cycle_start)))
        if errors:
            raise RuntimeError("C2 stopped") from errors[0]
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        if worker.ident is not None:
            worker.join(timeout=5.)
        if camera is not None:
            camera.disconnect()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
