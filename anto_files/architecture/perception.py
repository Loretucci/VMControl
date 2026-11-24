"""C2: all YOLO instances, using Antonio's masking and sphere-fit functions."""

from pathlib import Path
import numpy as np

from .contracts import Detection


def open_source(args):
    """Local replacement for the missing zivid_target_node dependency."""
    import zivid
    app = zivid.Application()
    if args.zdf:
        path = str(Path(args.zdf).expanduser())
        return app, None, lambda: zivid.Frame(path)
    camera = app.connect_camera()
    settings = zivid.Settings.load(str(Path(args.settings).expanduser()))
    return app, camera, lambda: camera.capture_2d_3d(settings)


def checked_calibration(path):
    from sfera_presa import load_calibration
    transform = load_calibration(path)
    if (not np.isfinite(transform).all()
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(transform[:3, :3]), 1.0, atol=1e-4)):
        raise ValueError("Calibration needs a finite, proper rigid rotation")
    return transform


def fit_mask(mask, xyz, calibration, radius_m, confidence, detection_id=0):
    """Preserve Antonio's free/fixed fit validation, return base-frame metres."""
    from sfera_presa import (mask_to_points, points_to_base, fit_sphere_free, fit_sphere_fixed,
                             MIN_POINTS, MAX_RADIUS_ERR_MM, MAX_RMS_MM, MAX_CENTRE_DIFF_MM)
    if mask.shape != xyz.shape[:2] or not mask.any():
        return None
    points, _, _, _ = mask_to_points(mask, xyz)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < MIN_POINTS:
        return None
    points = points_to_base(points, calibration)
    center_free, radius, _ = fit_sphere_free(points)
    center, rms = fit_sphere_fixed(points, center_free, radius=radius_m * 1000)
    if (not np.isfinite(center).all() or not np.isfinite(radius) or not np.isfinite(rms)
            or abs(radius - radius_m * 1000) > MAX_RADIUS_ERR_MM or rms > MAX_RMS_MM
            or np.linalg.norm(center - center_free) > MAX_CENTRE_DIFF_MM):
        return None
    return Detection(tuple(float(x) for x in center / 1000), float(confidence), radius_m, detection_id)


class Perception:
    def __init__(self, weights, device, calibration, radius_m=0.033, classes=(49,), confidence=0.15):
        from ultralytics import YOLO
        self.model = YOLO(str(Path(weights).expanduser()))
        self.device, self.calibration = device, calibration
        self.radius_m, self.classes, self.confidence = radius_m, list(classes), confidence

    def process(self, xyz, bgr):
        from sfera_presa import RESOLUTION
        results = self.model.predict(bgr, classes=self.classes, conf=self.confidence,
                                     imgsz=RESOLUTION, retina_masks=True, device=self.device, verbose=False)
        result = results[0]
        if result.masks is None or len(result.boxes) == 0:
            return ()
        confidences = result.boxes.conf.cpu().numpy()
        masks = result.masks.data.cpu().numpy()
        objects = []
        # Selection belongs to Pmc: do not argmax here as the original segment().
        for index, (mask, confidence) in enumerate(zip(masks, confidences)):
            item = fit_mask(mask > 0.5, xyz, self.calibration, self.radius_m, confidence, index)
            if item is not None:
                objects.append(item)
        return tuple(objects)
