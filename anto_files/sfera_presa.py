# [NEW 12/11/2026]
"""
sfera_presa.py - offline test: YOLO mask -> 3D points -> sphere fit -> two grasp points.

Input : .zdf files 
Output: sphere centre/radius and grasp points in the robot BASE frame (mm), plus a 3D plot.
        (Steps 1-3 work in the camera frame; points are moved to the base frame before the sphere fit.)

Usage : python sfera_presa.py --device 0 --out out             (offline: all .zdf files in --data)
        python sfera_presa.py --device 0 --out out --live      (live: capture from the camera, window, s = save, q = quit)

NOTE: consider adding RANSAC around the sphere fit (step 4) to reject outliers at the same depth as the ball
      (touching balls/apples, box walls); to be tested once the box with several balls/apples is ready.
"""

# --- Imports ---
import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares   # Step 5

BALL_RADIUS_MM=33.0
CLASS=49
RESOLUTION=1280
CONFIDENCE=0.15
# Step 3 parameters
EROSION_RATIO = 0.10   # erosion kernel = 10% of the mask equivalent radius
Z_WINDOW_MM = 40.0     # keep points within +/- 40 mm of the median depth (HARD CODED FOR A tenni BALL with diameter=66mm)
MIN_POINTS = 50        # minimum number of 3D points to trust the sphere fit
# Step 6-7 parameters
GRIPPER_MARGIN_MM = 20.0                       # extra opening beyond the ball diameter
PREGRASP_MM = 100.0                            # pre-grasp height above the ball centre
PLOT_MAX_POINTS = 3000                         # subsample points in the 3D plot
# [NEW 13/11/2026] Fit validity check: a wrong centre must never reach the robot
MAX_RADIUS_ERR_MM = 5.0    # |r_free - BALL_RADIUS_MM| above this -> not the ball / bad points
MAX_RMS_MM = 2.0           # RMS of the fixed-radius fit above this -> outliers (e.g. tape, occlusion)
MAX_CENTRE_DIFF_MM = 5.0   # |c_fix - c_free| above this -> the two fits disagree
# [NEW 13/11/2026] Step 6 in the robot BASE frame (the camera is tilted: camera -z is not vertical)
UP_B = np.array([0.0, 0.0, 1.0])   # vertical in the base frame
GRASP_YAW_DEG = 0.0                # closing direction u = (cos yaw, sin yaw, 0) in the base frame
DEFAULT_CALIB = "~/zivid_ws/calib_board_2026-11-12_1628/T_cam_to_base_Zivid_board.npy"  # board calibration 12/11/2026 (after robot move)
# [NEW 13/11/2026] Live mode
DEFAULT_SETTINGS = "~/Scrivania/Tesi/First_Ex_LAB_VMC_OmarLibrary_27-10/zivid_camera_settings.yml"  # capture settings on the GPU PC
LIVE_WINDOW_WIDTH = 1000   # width of the live window [px] (the image is resized only for display)

# --- Parameters (YOLO, erosion, depth filter, ball radius, gripper margin) ---
def build_parser():
    parser = argparse.ArgumentParser(
        description="Offline test: YOLO mask -> 3D points -> sphere fit -> grasp points on Zivid .zdf files")

    parser.add_argument("--device", type=str, default="0",  # GPU 0 in the lab
                        help='Inference device: "0" = GPU 0, "1" = GPU 1, "cpu" = CPU (default "0")')

    parser.add_argument("--data", type=str, default="~/Scrivania/Tesi/percezione/pallina/zdf",  # lab path of the .zdf files
                        help="Folder containing the .zdf files")
    parser.add_argument("--model-weight", type=str, default="~/Scrivania/Tesi/percezione/pallina/yolov8s-seg.pt",  # lab path of the weights
                        help="Path of the YOLO-seg weights (.pt)")
    parser.add_argument("--out", type=str, default="out",
                        help="Folder for check images and plots")
    parser.add_argument("--show", action="store_true",
                        help="Open the 3D plot window for each file")
    parser.add_argument("--calib", type=str, default=DEFAULT_CALIB,
                        help="Hand-eye result T_B_C (4x4, translation in mm) as .npy")
    # [NEW 13/11/2026] Live mode
    parser.add_argument("--live", action="store_true",
                        help="Capture from the camera in a loop instead of reading .zdf files (s = save, q = quit)")
    parser.add_argument("--settings", type=str, default=DEFAULT_SETTINGS,
                        help="Zivid capture settings (.yml from Zivid Studio), used only with --live")
    return parser


# --- Step 1: load .zdf (xyz, bgr) zivid data file ---
def _load_zdf(path)-> (tuple):  #return xyz, bgr

    """Load a Zivid .zdf (point cloud + settings + info camera) file and return the point cloud and the colour image.

    Returns:
        xyz: (H, W, 3) float32, coordinates in the camera frame [mm], NaN where no measurement. float32 : 32 bit= 4byte, where first bit = sign, 8bit for the exponent, 23 bit for mantissa (significant digits, i.e. about 7 decimal digits)
        bgr: (H, W, 3) uint8, colour image aligned pixel-by-pixel with xyz (OpenCV/YOLO format). uint8= unsigned 8bit=1byte, value from 0 to 255
    """
    # Open the saved frame (zivid.Application() must already exist, created once in main)
    import zivid
    frame = zivid.Frame(str(path))
    return frame_to_arrays(frame)


# [NEW 13/11/2026] Same extraction for a saved frame (offline) and a live capture
def frame_to_arrays(frame):
    """From a zivid.Frame (loaded from .zdf or just captured) to xyz [mm] and the BGR image."""
    import cv2
    # Point cloud: 3D points and colour come from the same capture, so they are aligned
    point_cloud = frame.point_cloud()

    # XYZ coordinates in mm; invalid pixels are NaN
    xyz = point_cloud.copy_data("xyz")

    # Colour as RGBA (4 channels: red, green, blue, alpha)
    rgba = point_cloud.copy_data("rgba")

    # YOLO (Ultralytics) expects numpy images in OpenCV order: 3 channels B, G, R.
    # This drops the alpha channel and swaps red and blue.
    bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)

    return xyz, bgr  #bgr needed for yolo, Zivid works with RGBA , A= alfa=transparency
        


# --- Step 2: YOLO segmentation (classes=[49], conf=0.15, imgsz=1280, retina_masks=True) ---
def segment(model, bgr, device):
    """Run YOLO (model: yolov8s-seg , model_weight: yolov8s-seg.pt) on one BGR image and keep the most confident detection.

    Returns:
        mask: (H, W) bool, True on the pixels of the detected object only(same size as the input image) otherwise false in the rest of the image
        conf: float, confidence of that detection
        (None, None) if nothing is detected
    """
    results = model.predict(bgr,                   # image
                            classes=[CLASS],       # COCO class filter (49 = orange, used for the tennis ball)
                            conf=CONFIDENCE,       # minimum confidence
                            imgsz=RESOLUTION,      # network input size 
                            retina_masks=True,     # masks returned at the original image resolution
                            device=device,         # "0" = GPU 0, "cpu" = CPU
                            verbose=False)         # no print at each call

    # predict() returns a list with one result( result = an object containing all the detections finded in the image) per image
    r = results[0]  #we are passing only 1 image now

    # No detection of the requested class
    if r.masks is None or len(r.boxes) == 0:   # r.boxes : rectangle that contain the object detectde.( .boxes contains confidence and classes)
                                               # len. = number of detections finded = number of boxes
        return None, None

    # Confidences as numpy array (torch tensor may be on the GPU)
    confs = r.boxes.conf.cpu().numpy()    #.cpu() : copia il tensore dalla VRAM della GPU alla RAM della cpu perche numpy lavora sulla cpu
                                          #.numpy() : lo converte in array numpy, che puoi usare con np.argmax.
    i = int(np.argmax(confs))  # index of the best detection (WE ARE SEARCHING ONLY 1 BALL NOW)

    # Mask values gives the prob that under a certain pixel there is an object (a particular class)
    # [0, 1] -> boolean mask  (ex: from 1.0 to 1 -- .data already contains only 1 and 0 but in decimal form)
    mask = r.masks.data[i].cpu().numpy() > 0.5   

    return mask, float(confs[i])

# --- Step 3: erode mask, extract 3D points, remove NaN, filter around median z ---
def mask_to_points(mask, xyz):

    
    """From the YOLO mask to the 3D points of the ball surface.

    Returns:
        pts: (N, 3) float64, points in the camera frame [mm]
        mask_eroded: (H, W) bool, mask after erosion
        r_px: float, equivalent radius of the original mask [px]
        k: int, size of the erosion kernel [px]
    """
    import cv2
    # Equivalent radius in pixels: radius of a circle with the same area as the mask (mask.sum is the area)
    r_px = np.sqrt(mask.sum() / np.pi)    # 

    # Kernel(morphological filter) size proportional to the ball size in the image, at least 3 px (max(3...)), 
    # odd (needs a centre that is a pixel's centre=anchor point, not a corner)
    k = max(3, int(EROSION_RATIO * r_px))
    if k % 2 == 0:  # odd
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))  # elliptic: uniform on round objects 

    # cv2.erode works on uint8 images, not on booleans then >0 converts them in boolenas
    mask_eroded = cv2.erode(mask.astype(np.uint8), kernel) > 0

    # Boolean indexing: (H, W, 3)[(H, W)] -> (N, 3), one 3D point per True pixel (thankss to Zivid's point cloud organization)
    pts = xyz[mask_eroded]

    # Remove pixels without a valid 3D measurement (NaN in any coordinate)
    pts = pts[~np.isnan(pts).any(axis=1)]

    # Depth filter: drop points far from the median z (background stuck to the mask edges)
    if len(pts) > 0:
        z_med = np.median(pts[:, 2])
        pts = pts[np.abs(pts[:, 2] - z_med) < Z_WINDOW_MM]

    # float64 for the sphere fit (squared coordinates ~1e6 mm^2)
    return pts.astype(np.float64), mask_eroded, r_px, k
#-----------------------------------------------------------------------------------

# --- [NEW 13/11/2026] Step 3b: camera frame -> robot base frame ---
def load_calibration(path):
    """Load T_B_C (camera -> robot base), translation in mm. Same checks as zivid_target_node.py."""
    T_B_C = np.load(str(Path(path).expanduser()))
    if T_B_C.shape != (4, 4):
        raise ValueError(f"Wrong shape: expected (4, 4), got {T_B_C.shape}")
    if not np.allclose(T_B_C[3, :], [0, 0, 0, 1]):
        raise ValueError(f"Wrong last row: expected [0, 0, 0, 1], got {T_B_C[3, :]}")
    print(f"Calibration loaded from {path}, translation [mm]: {np.round(T_B_C[:3, 3], 1)}")
    return T_B_C


def points_to_base(pts_C, T_B_C):
    """Transform (N, 3) points from camera frame to base frame, both in mm: p_B = R p_C + t."""
    R = T_B_C[:3, :3]
    t = T_B_C[:3, 3]
    return pts_C @ R.T + t
#-----------------------------------------------------------------------------------

# --- Step 4: sphere fit with free radius (linear least squares) + RMS of residuals ---
def fit_sphere_free(pts):
    """Algebraic sphere fit: |p - c|^2 = r^2 rewritten as a linear system.

    x^2 + y^2 + z^2 = 2*cx*x + 2*cy*y + 2*cz*z + d,   with d = r^2 - |c|^2
    Unknowns u = [cx, cy, cz, d], solved with least squares (A u = b).

    Returns:
        c: (3,) centre [mm], same frame as pts (base frame in process_file)
        r: radius [mm] (used to check with BALL_RADIUS_MM in step 5)
        rms: RMS(root mean square) of the residuals |p - c| - r [mm]
    """
    # A: one row [2x, 2y, 2z, 1] per point -> (N, 4)
    A = np.column_stack((2 * pts, np.ones(len(pts))))

    # b: x^2 + y^2 + z^2 for each point -> (N,)
    b = np.sum(pts**2, axis=1)

    # Least squares solution of A u = b
    u, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = u[:3]
    d = u[3]

    # From d = r^2 - |c|^2
    r = np.sqrt(d + c @ c)

    # Residuals: signed distance of each point from the sphere surface
    residuals = np.linalg.norm(pts - c, axis=1) - r
    rms = np.sqrt(np.mean(residuals**2))

    return c, r, rms
#-----------------------------------------------------------------------------------

# --- Step 5: sphere fit with fixed radius (scipy least_squares) Improving the step 4 centre ---
def fit_sphere_fixed(pts, c0, radius=BALL_RADIUS_MM):
    """Sphere fit with known radius: only the centre is estimated (more robust on a partial cap).

    Minimises sum((|p - c| - radius)^2) starting from c0 (centre of the free-radius fit).

    Returns:
        c: (3,) centre [mm], same frame as pts (base frame in process_file)
        rms: RMS of the residuals [mm]
    """
    def residuals(c):
        # Distance of each point from the sphere surface
        return np.linalg.norm(pts - c, axis=1) - radius

    sol = least_squares(residuals, c0)
    rms = np.sqrt(np.mean(sol.fun**2))
    return sol.x, rms
#-----------------------------------------------------------------------------------

# --- Step 6: grasp points in the BASE frame ---
# [NEW 13/11/2026] vertical approach along +z_B, closing direction horizontal in the base frame
def grasp_points(c_B, radius=BALL_RADIUS_MM, yaw_deg=GRASP_YAW_DEG):
    """Simple parallel-jaw grasp on a sphere, approach from above. All points in the base frame [mm]."""
    yaw = np.deg2rad(yaw_deg)
    u = np.array([np.cos(yaw), np.sin(yaw), 0.0])  # horizontal closing direction (u and -u are equivalent)
    return {
        "tcp": c_B.copy(),                                  # TCP = ball centre (fingers close on the equator)
        "g1": c_B + radius * u,                             # contact point finger 1
        "g2": c_B - radius * u,                             # contact point finger 2
        "u": u,
        "opening_mm": 2 * radius + GRIPPER_MARGIN_MM,       # gripper opening before closing
        "pregrasp": c_B + PREGRASP_MM * UP_B,               # straight above the ball, same orientation
    }
#-----------------------------------------------------------------------------------

# --- Step 7: 3D plot (points, sphere, centre, g1, g2, pre-grasp) ---
def plot_result(pts, c, radius, grasp, title, out_png, show=False):
    """3D plot of the surface points, fitted sphere and grasp points (base frame, z up)."""
    import matplotlib.pyplot as plt
    # Subsample to keep the plot light
    if len(pts) > PLOT_MAX_POINTS:
        idx = np.random.default_rng(0).choice(len(pts), PLOT_MAX_POINTS, replace=False)
        pts_plot = pts[idx]
    else:
        pts_plot = pts

    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(projection="3d")

    # Measured points (visible cap of the ball)
    ax.scatter(*pts_plot.T, s=1, c="gray", alpha=0.5, label="ball surface points")

    # Fitted sphere as wireframe
    th, ph = np.meshgrid(np.linspace(0, 2 * np.pi, 30), np.linspace(0, np.pi, 15))
    ax.plot_wireframe(c[0] + radius * np.cos(th) * np.sin(ph),
                      c[1] + radius * np.sin(th) * np.sin(ph),
                      c[2] + radius * np.cos(ph),
                      color="tab:blue", linewidth=0.4, alpha=0.6)

    # Centre, grasp points and pre-grasp
    ax.scatter(*c, color="black", s=40, label="centre / TCP")
    g = np.vstack((grasp["g1"], grasp["g2"]))
    ax.scatter(*g.T, color="red", s=60, label="grasp points g1, g2")
    ax.plot(*g.T, color="red", linewidth=1)
    ax.scatter(*grasp["pregrasp"], color="green", s=40, label="pre-grasp")
    ax.plot(*np.vstack((c, grasp["pregrasp"])).T, color="green", linestyle="--", linewidth=1)

    # Equal scale on the three axes, otherwise the sphere looks like an ellipsoid
    half = PREGRASP_MM + radius
    ax.set_xlim(c[0] - half, c[0] + half)
    ax.set_ylim(c[1] - half, c[1] + half)
    ax.set_zlim(c[2] - half, c[2] + half)
    ax.set_box_aspect((1, 1, 1))

    ax.set_xlabel("x base [mm]")
    ax.set_ylabel("y base [mm]")
    ax.set_zlabel("z base [mm]")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8)

    fig.savefig(out_png, dpi=120)
    if show:
        plt.show()
    plt.close(fig)
#-----------------------------------------------------------------------------------

# --- Step 8: main loop over all .zdf files + summary table ---
def process_file(path, model, args, out_dir, T_B_C):
    """Full pipeline on one .zdf file. Returns one row for the summary table."""
    xyz, bgr = _load_zdf(path)
    row, _ = process_arrays(xyz, bgr, path.stem, model, args, out_dir, T_B_C, save=True)
    return row


# [NEW 13/11/2026] Core of the pipeline, shared by offline and live mode
def process_arrays(xyz, bgr, name, model, args, out_dir, T_B_C, save=True):
    """Steps 2-7 on one capture. Returns (row, overlay): summary row and BGR image with the masks.

    save=True writes the check images and the 3D plot in out_dir (offline, or 's' in live mode).
    """
    import cv2
    row = {"file": name}
    overlay = bgr.copy()
    print(f"\n=== {name} ===")

    # Step 1: point cloud and colour image
    z = xyz[:, :, 2]
    print(f"xyz {xyz.shape} {xyz.dtype}, bgr {bgr.shape} {bgr.dtype}, "
          f"NaN {np.isnan(xyz).sum()}, z {np.nanmin(z):.1f}-{np.nanmax(z):.1f} mm")
    if save:
        cv2.imwrite(str(out_dir / f"{name}_1_bgr.png"), bgr)  # ball must look yellow

    # Step 2: segmentation
    mask, conf = segment(model, bgr, args.device)
    if mask is None:
        print("No detection")
        row["status"] = "no detection"
        return row, overlay
    assert mask.shape == xyz.shape[:2], f"mask {mask.shape} vs xyz {xyz.shape[:2]}"
    row["conf"] = conf

    # Step 3: 3D points
    pts, mask_eroded, r_px, k = mask_to_points(mask, xyz)
    print(f"conf {conf:.2f}, r_px {r_px:.1f}, kernel {k}, "
          f"pixels {mask.sum()} -> {mask_eroded.sum()}, 3D points {len(pts)}")
    overlay[mask] = (0, 255, 0)          # original mask: green
    overlay[mask_eroded] = (0, 0, 255)   # eroded mask: red
    if save:
        cv2.imwrite(str(out_dir / f"{name}_2_mask.png"), overlay)
    row["n_pts"] = len(pts)
    if len(pts) < MIN_POINTS:
        print("Too few 3D points: sphere fit not reliable")
        row["status"] = "few points"
        return row, overlay

    # [NEW 13/11/2026] From here on everything is in the base frame [mm]
    pts = points_to_base(pts, T_B_C)

    # Step 4: free-radius fit (also a sanity check on the radius)
    c_free, r_free, rms_free = fit_sphere_free(pts)
    print(f"free fit : c {np.round(c_free, 1)}, r {r_free:.1f} mm, RMS {rms_free:.2f} mm, "
          f"surface_z - c_z {np.median(pts[:, 2]) - c_free[2]:.1f} mm")
    
    # Step 5: fixed-radius fit (centre used for grasping)
    c_fix, rms_fix = fit_sphere_fixed(pts, c_free)
    print(f"fixed fit: c {np.round(c_fix, 1)}, RMS {rms_fix:.2f} mm, "
          f"|c_fix - c_free| {np.linalg.norm(c_fix - c_free):.1f} mm")

    # [NEW 13/11/2026] Reject unreliable fits (e.g. p03: tape on the ball)
    centre_diff = np.linalg.norm(c_fix - c_free)
    if (abs(r_free - BALL_RADIUS_MM) > MAX_RADIUS_ERR_MM
            or rms_fix > MAX_RMS_MM
            or centre_diff > MAX_CENTRE_DIFF_MM):
        print(f"Bad fit: r_free {r_free:.1f} mm, RMS {rms_fix:.2f} mm, centre diff {centre_diff:.1f} mm")
        row.update(status="bad fit", r_free=r_free, rms_free=rms_free, rms_fix=rms_fix)
        return row, overlay

    # Step 6: grasp points
    grasp = grasp_points(c_fix)
    print(f"g1 {np.round(grasp['g1'], 1)}, g2 {np.round(grasp['g2'], 1)}, "
          f"opening {grasp['opening_mm']:.0f} mm, pre-grasp {np.round(grasp['pregrasp'], 1)}")

    # Step 7: 3D plot
    if save:
        plot_result(pts, c_fix, BALL_RADIUS_MM, grasp,
                    f"{name}  r_free {r_free:.1f} mm (RMS {rms_free:.2f}) | r fixed {BALL_RADIUS_MM:.0f} mm (RMS {rms_fix:.2f})",
                    out_dir / f"{name}_3_sphere.png", show=args.show)

    row.update(status="ok", r_free=r_free, rms_free=rms_free, rms_fix=rms_fix,
               c_fix=c_fix, g1=grasp["g1"], g2=grasp["g2"])
    return row, overlay

#------------------------------------------------------------------------------------


# [NEW 13/11/2026] Live mode: capture -> pipeline -> window, no files unless 's' is pressed
def draw_status(img, row):
    """Write the result of one capture on the image (in place)."""
    import cv2
    status = row.get("status", "-")
    colour = (0, 200, 0) if status == "ok" else (0, 0, 255)   # BGR: green ok, red otherwise
    lines = [f"status: {status}"]
    if "conf" in row:
        lines.append(f"conf {row['conf']:.2f}   3D points {row.get('n_pts', 0)}")
    if "r_free" in row:
        lines.append(f"r_free {row['r_free']:.1f} mm   RMS fix {row['rms_fix']:.2f} mm")
    if status == "ok":
        c = row["c_fix"]
        lines.append(f"centre base [mm]: {c[0]:.1f}  {c[1]:.1f}  {c[2]:.1f}")
    lines.append("s = save   q = quit")
    for i, text in enumerate(lines):
        cv2.putText(img, text, (20, 50 + 45 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.2, colour, 3)


def run_live(app, model, args, out_dir, T_B_C):
    """Capture in a loop from the camera and show the result; 's' saves .zdf + check images + 3D plot."""
    import cv2
    import zivid
    camera = app.connect_camera()   # only one program at a time: close Zivid Studio and the ArUco node
    print(f"Connected to camera {camera.info.serial_number} ({camera.info.model_name})")
    settings = zivid.Settings.load(str(Path(args.settings).expanduser()))
    print(f"Settings loaded from {args.settings}")

    window = "sfera_presa live (s = save, q = quit)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    n_saved = 0
    while True:
        frame = camera.capture_2d_3d(settings)   # same zivid.Frame as an opened .zdf
        xyz, bgr = frame_to_arrays(frame)
        row, overlay = process_arrays(xyz, bgr, "live", model, args, out_dir, T_B_C, save=False)

        draw_status(overlay, row)
        h, w = overlay.shape[:2]
        cv2.imshow(window, cv2.resize(overlay, (LIVE_WINDOW_WIDTH, int(h * LIVE_WINDOW_WIDTH / w))))
        key = cv2.waitKey(1) & 0xFF   # also refreshes the window

        if key == ord("q"):
            break
        if key == ord("s"):
            # Save the capture: .zdf (for the dataset / offline tests) + the usual check images and plot
            n_saved += 1
            name = f"live_{n_saved:02d}"
            frame.save(str(out_dir / f"{name}.zdf"))
            process_arrays(xyz, bgr, name, model, args, out_dir, T_B_C, save=True)
            print(f"Saved {name}.zdf and check images in {out_dir}")

    cv2.destroyAllWindows()


def main():
    args = build_parser().parse_args()
    import zivid
    from ultralytics import YOLO

    # Zivid application: needed also to open .zdf files, created once
    app = zivid.Application()

    # Load YOLO once (in the ROS node it will be loaded at start-up)
    model = YOLO(str(Path(args.model_weight).expanduser()))
    T_B_C = load_calibration(args.calib)
#-----------------------------------------------------------------------------------

    out_dir = Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    # [NEW 13/11/2026] Live mode: capture from the camera instead of reading files
    if args.live:
        run_live(app, model, args, out_dir, T_B_C)
        return

    data_dir = Path(args.data).expanduser()

    files = sorted(data_dir.glob("*.zdf"))
    print(f"Found {len(files)} .zdf files in {data_dir}")

    rows = [process_file(f, model, args, out_dir, T_B_C) for f in files]

    # Summary table
    print("\n" + "=" * 110)
    print(f"{'file':<24}{'status':<14}{'conf':>6}{'n_pts':>8}{'r_free':>8}{'RMSfree':>9}"
          f"{'RMSfix':>8}   centre fixed fit [mm]")
    for r in rows:
        if r.get("status") == "ok":
            print(f"{r['file']:<24}{r['status']:<14}{r['conf']:>6.2f}{r['n_pts']:>8}"
                  f"{r['r_free']:>8.1f}{r['rms_free']:>9.2f}{r['rms_fix']:>8.2f}   "
                  f"{np.round(r['c_fix'], 1)}")
        elif r.get("status") == "bad fit":
            print(f"{r['file']:<24}{r['status']:<14}{r['conf']:>6.2f}{r['n_pts']:>8}"
                  f"{r['r_free']:>8.1f}{r['rms_free']:>9.2f}{r['rms_fix']:>8.2f}   (rejected)")
        else:
            print(f"{r['file']:<24}{r.get('status', '-'):<14}")

if __name__=="__main__":
    main()
