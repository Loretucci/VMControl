"""
H2 - Zivid ArUco detection: marker pose in robot base frame.

Step 1 (no ROS): capture -> detect marker -> T_B_M = T_B_C @ T_C_M -> print.
                C = camera
                B =Base
                M= Marker  
"""

import argparse
import time
from pathlib import Path

import numpy as np

# zivid is imported lazily inside functions, so the math part
# can be tested on a PC without the Zivid SDK.

DEFAULT_CALIB = "~/zivid_ws/calib_2026-10-21/calibration_outputs/T_cam_to_base_Zivid.npy"
CUBE_SIZE_MM = None  # TODO: measure the ArUco cube side servira per il grasping non per la detection


def build_parser():
    parser = argparse.ArgumentParser(description="Zivid ArUco detection -> target in robot base frame")

    parser.add_argument("--calib", default=DEFAULT_CALIB,
                        help="hand-eye result T_B_C (4x4, mm) as .npy")
    
    parser.add_argument("--dict", default="aruco6x6_50",                # [05/11] lab cubes (found with --scan). aruco6x6_50 = 6x6 bit grid, 50 markers
                        help="ArUco dictionary name (see MarkerDictionary.valid_values())")
    
    parser.add_argument("--marker-id", type=int, default=0,                 # [05/11] cube used in the tests
                        help="ID of the marker to track")
    
    parser.add_argument("--zdf", default=None,                          #Zivid Data File, il formato con cui Zivid salva una cattura (point cloud, immagine a colori e i settings usati)
                        help="optional: work offline on a saved .zdf frame")
    
    parser.add_argument("--settings", default=None,                     #i parametri di acquisizione della camera, cioè tempo di esposizione, apertura, guadagno, luminosità del proiettore, numero di acquisizioni (HDR), filtri sulla point cloud e parametri dell’immagine 2D a colori
                        help="optional: capture settings .yml exported from Zivid Studio")
    
    parser.add_argument("--scan", action="store_true",                              # scan identifica l effettivo numero di bit degli aruko del lab per trovare il dizionario corrispondente
                        help="search all dictionaries and IDs in one frame, then exit")
    
    parser.add_argument("--period", type=float, default=1.0,                #dipende dal setting
                        help="seconds between two captures")
    
    parser.add_argument("--approach", type=float, default=100.0,                #la distanza in mm sopra la faccia del marker dove mandare il TCP
                        help="approach offset above the marker face [mm], along -z of the marker")
    parser.add_argument("--selftest", action="store_true",
                        help="check the frame math with a fake marker pose (no camera, no Zivid SDK)")

    # --- ROS ---
    parser.add_argument("--ros", action="store_true",
                        help="run as a ROS 2 node: publish the marker pose instead of printing it")
    parser.add_argument("--topic", default="/h2/marker_pose",
                        help="output topic (geometry_msgs/PoseStamped, base frame, meters)")
    parser.add_argument("--frame-id", default="fr3_link0",
                        help="frame_id written in the message header (robot base frame)")
    return parser


def load_calibration(path):
    """Load T_B_C (camera -> robot base), translation in mm."""
    path = Path(path).expanduser()
    T_B_C = np.load(path)

    if T_B_C.shape != (4, 4):
        raise ValueError(f"Wrong shape: expected (4, 4), got {T_B_C.shape}")
    #Cech on last row of the matrix NOTA: perche deve essere pe r forza 0 0 0 1
    if not np.allclose(T_B_C[3, :], [0, 0, 0, 1]):
        raise ValueError(f"Wrong last row: expected [0, 0, 0, 1], got {T_B_C[3, :]}")

    print(f"Calibration loaded from {path}")
    print(f"  translation [mm]: {np.round(T_B_C[:3, 3], 2)}")  # expected ~ [870.6, -75.0, 487.8]
    return T_B_C


def _pick_settings(zivid, camera, settings_path):   #NOta: _ davanti alla funzione in python è una convenzione per dire che è una funzione usata internamente al file 
    """Capture settings: .yml from Studio if given, otherwise the first available preset."""
    if settings_path is not None:
        settings = zivid.Settings.load(str(Path(settings_path).expanduser()))
        print(f"Settings loaded from {settings_path}")
    else:
        categories = zivid.presets.categories(camera.info.model)
        category = categories[0]
        preset = category.presets[0]
        settings = preset.settings
        print(f"Using preset: {category.name} / {preset.name}")

    if settings.color is None:
        raise RuntimeError("Settings have no 2D color part: marker detection needs it")
    return settings


def open_source(args):
    """Return (app, camera, get_frame) named the source for the main. Keep app and camera alive while capturing. 
        THis function use _pick_settings function defined before"""
    import zivid

    app = zivid.Application()  # must exist before any Frame/Camera, also offline punto d’ingresso dell’SDK: inizializza 
                                # la libreria Zivid, cioè driver, contesto GPU/OpenCL per calcolare la point cloud

    #Se ce un Zivid Data File già salvato-->OFFLINE
    if args.zdf:
        frame = zivid.Frame(str(Path(args.zdf).expanduser()))
        print(f"Offline mode: {args.zdf}")

        def get_frame():
            return frame

        return app, None, get_frame   #none perche simao offline
    
    #Altriemnti se siamo ONLINE
    camera = app.connect_camera()                                   # COnnection real time with the camera
    print(f"Connected to camera {camera.info.serial_number} ({camera.info.model_name})")
    settings = _pick_settings(zivid, camera, args.settings)

    def get_frame():
        return camera.capture_2d_3d(settings)           # Ti da indfo 2D: RGB  allineata alla point clud -> per identificare il marker
                                                        # Ti da info 3D: XYZ,RGB,Normale al punto, SNR)
                                                        # È la parte piu pesante del codice restituisce in breve un .zdf
                                                        # IL tempo dell'acquisizione dipende dal settings

    return app, camera, get_frame

def scan_markers(frame):
    """Try every ArUco dictionary and every ID on one frame; print what is found.

    Used once to discover which dictionary/ID the lab cubes use.
    Note: dictionaries overlap (4x4_50 is contained in 4x4_100, ...): pick the smallest one that works.
    """
    import zivid

    MarkerDictionary = zivid.calibration.MarkerDictionary
    found_any = False

    for dictionary in MarkerDictionary.valid_values():
        ids = list(range(MarkerDictionary.marker_count(dictionary)))
        result = zivid.calibration.detect_markers(frame, ids, dictionary)
        markers = result.detected_markers()
        for marker in markers:
            found_any = True
            p_C = np.asarray(marker.pose.to_matrix())[:3, 3]  # marker center in camera frame [mm]
            print(f"{dictionary:>14s}  id={marker.identifier:<4d}  p_C [mm] = {np.round(p_C, 1)}")

    if not found_any:
        print("Scan: no marker found in any dictionary")


def detect_marker(frame, marker_id, dictionary):
    """Detect one marker. Return (T_C_M, corners_C) in mm, or None if not found.

    T_C_M:     4x4 pose of the marker frame M in the camera frame C
    corners_C: 4x3 marker corners in the camera frame (used only as a cross-check)
    """
    import zivid

    result = zivid.calibration.detect_markers(frame, [marker_id], dictionary) #Contiene: 1) .valid() (la detection è andata a buon fine?),
                                                                              #          2) .allowed_marker_ids() (gli ID che avevi chiesto)
                                                                              #          3) .detected_markers()
    if not result.valid():
        return None

    markers = result.detected_markers()                                       # Estrae la lista da result con TT i marker trovati con l 'ID richiesto marker:id
    if len(markers) == 0:
        return None  # no aruco trovati

    marker = markers[0]                                                     # Restituisce l primo marker, con: 1).identifier, 
                                                                            #                                  2) .pose 
                                                                            #                                  3) .corners_in_camera_coordinates
    T_C_M = np.asarray(marker.pose.to_matrix())
    corners_C = np.asarray(marker.corners_in_camera_coordinates)
    return T_C_M, corners_C


def marker_to_base(T_B_C, T_C_M, approach_mm):
    """Express the marker in the robot base frame.

    Returns:
      T_B_M      4x4 marker pose in base frame (mm)
      p_B        marker center (top face of the cube) in base frame [m]
      z_M        marker z axis in base frame (unit vector)
      p_approach point approach_mm away from the marker face along -z_M, in base frame [m]
                 (same idea as touch_tool in Zivid's touch_gui.py)
    """
    T_B_M = T_B_C @ T_C_M                       # B<-C * C<-M = B<-M
    p_B = T_B_M[:3, 3] / 1000.0                 # mm -> m MuJoCo, ROS e il VMC lavorano in metri
    z_M = T_B_M[:3, 2]
    offset_M = np.array([0.0, 0.0, -approach_mm, 1.0])  # homogeneous point in marker frame
    p_approach = (T_B_M @ offset_M)[:3] / 1000.0
    return T_B_M, p_B, z_M, p_approach


def rotmat_to_quat(R):
    """Rotation matrix (3x3) -> unit quaternion [x, y, z, w] (ROS order).

    Shepperd's method: pick the largest of (trace, R00, R11, R22) to avoid
    dividing by a small number. Written here to avoid a scipy dependency.
    """
    R = np.asarray(R, dtype=float)
    trace = R[0, 0] + R[1, 1] + R[2, 2]

    if trace > 0.0:
        s = 2.0 * np.sqrt(1.0 + trace)          # s = 4 * w
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])   # s = 4 * x
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])   # s = 4 * y
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])   # s = 4 * z
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s

    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def selftest():
    """Check marker_to_base with the 21/10 calibration and a fake marker 800 mm in front of the camera."""
    R = np.array([[0.12606, 0.89809, -0.42136],
                  [0.99135, -0.09842, 0.08681],
                  [0.03649, -0.42866, -0.90273]])
    t = np.array([870.62, -74.97, 487.80])  # mm
    T_B_C = np.eye(4)
    T_B_C[:3, :3] = R
    T_B_C[:3, 3] = t

    T_C_M = np.eye(4)
    T_C_M[2, 3] = 800.0  # marker on the optical axis, 800 mm away

    _, p_B, z_M, p_approach = marker_to_base(T_B_C, T_C_M, approach_mm=100.0)

    expected = (R[:, 2] * 800.0 + t) / 1000.0   # point along the camera z axis
    print(f"p_B        = {np.round(p_B, 4)}  (expected {np.round(expected, 4)})")
    print(f"z_M        = {np.round(z_M, 4)}")
    print(f"p_approach = {np.round(p_approach, 4)}")
    assert np.allclose(p_B, expected, atol=1e-9), "marker_to_base: wrong translation"
    assert p_approach[2] > p_B[2], "approach point is not above the marker"

    # Quaternion check: marker flat on the table, z pointing down = 180 deg about x -> [1, 0, 0, 0]
    q = rotmat_to_quat(np.diag([1.0, -1.0, -1.0]))
    print(f"q(diag(1,-1,-1)) = {np.round(q, 4)}  (expected [1, 0, 0, 0])")
    assert np.allclose(np.abs(q), [1, 0, 0, 0], atol=1e-9), "rotmat_to_quat: wrong quaternion"
    print("Selftest OK")


def run_ros(args, T_B_C, get_frame):
    """ROS 2 mode: every args.period seconds capture, detect and publish the marker pose.

    Message: geometry_msgs/PoseStamped on args.topic
      header.stamp     = time taken just BEFORE the capture (lets H2 compute the age of the target)
      header.frame_id  = args.frame_id (robot base)
      pose.position    = marker center (top face) in base frame [m]
      pose.orientation = marker orientation in base frame (quaternion x, y, z, w)
    If the marker is not found nothing is published: H2 keeps the last valid target.
    The approach offset is applied by H2, not here.
    """
    # ROS imported lazily: --selftest and the print loop work without ROS
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import PoseStamped

    class ZividTargetNode(Node):
        def __init__(self):
            super().__init__("zivid_target_node")
            self.args = args
            self.T_B_C = T_B_C
            self.get_frame = get_frame
            # depth 1: only the latest marker pose matters
            self.pub = self.create_publisher(PoseStamped, args.topic, 1)
            # the capture blocks inside the callback (~0.1-0.5 s): fine, this node does nothing else
            self.timer = self.create_timer(args.period, self.on_timer)
            self.get_logger().info(
                f"Publishing marker id={args.marker_id} ({args.dict}) on {args.topic} "
                f"[frame {args.frame_id}] every {args.period} s")

        def on_timer(self):
            stamp = self.get_clock().now().to_msg()   # before the capture
            t0 = time.perf_counter()

            detection = detect_marker(self.get_frame(), self.args.marker_id, self.args.dict)
            if detection is None:
                self.get_logger().warn("marker not found", throttle_duration_sec=2.0)
                return

            T_C_M, _ = detection
            T_B_M, p_B, _, _ = marker_to_base(self.T_B_C, T_C_M, self.args.approach)
            q = rotmat_to_quat(T_B_M[:3, :3])

            msg = PoseStamped()
            msg.header.stamp = stamp
            msg.header.frame_id = self.args.frame_id
            msg.pose.position.x = float(p_B[0])
            msg.pose.position.y = float(p_B[1])
            msg.pose.position.z = float(p_B[2])
            msg.pose.orientation.x = float(q[0])
            msg.pose.orientation.y = float(q[1])
            msg.pose.orientation.z = float(q[2])
            msg.pose.orientation.w = float(q[3])
            self.pub.publish(msg)

            dt = time.perf_counter() - t0
            self.get_logger().info(f"p_B [m] = {np.round(p_B, 4)}   cycle = {dt:.3f} s")

    rclpy.init()
    node = ZividTargetNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    args = build_parser().parse_args()
    np.set_printoptions(precision=4, suppress=True)     # print iu ordinati degliarrey

    #-----------------------------------------------------------
    #CMD 1:Self test e poi esce (verifica le terne con i numeri)
    if args.selftest:
        selftest()
        return
    #-----------------------------------------------------------

    T_B_C = load_calibration(args.calib)
    app, camera, get_frame = open_source(args)  # keep app/camera referenced: connection stays open

    #-----------------------------------------------------------
    #CMD 2: cerca tutti i dizionari e gli ID in un frame, poi esce
    if args.scan:
        scan_markers(get_frame())
        return
    #-----------------------------------------------------------

    #-----------------------------------------------------------
    #CMD 5: nodo ROS, pubblica la posa del marker su args.topic (al posto del loop con le stampe)
    if args.ros:
        run_ros(args, T_B_C, get_frame)
        return
    #-----------------------------------------------------------

    print(f"Tracking marker id={args.marker_id} ({args.dict}), approach={args.approach} mm. Ctrl+C to stop.")
    try:

        #CMD 3: no flag da terminale allora loop live: cattura → detection → stampa, ogni period secondi
        while True:
            t0 = time.perf_counter()

            frame = get_frame()
            detection = detect_marker(frame, args.marker_id, args.dict)

            if detection is None:
                print("marker not found")

            else:
                T_C_M, corners_C = detection
                T_B_M, p_B, z_M, p_approach = marker_to_base(T_B_C, T_C_M, args.approach)

                p_C = T_C_M[:3, 3]
                center_check = np.linalg.norm(p_C - corners_C.mean(axis=0))  # should be ~0 mm, la mean trova il centro dell aruko
                dt = time.perf_counter() - t0

                print(f"p_C [mm] = {p_C}")
                print(f"p_B [m]  = {p_B}    z_M = {z_M}")
                print(f"p_approach [m] = {p_approach}")
                print(f"|p_C - mean(corners)| = {center_check:.2f} mm    cycle = {dt:.3f} s")
                print("-" * 60)

            #-----------------------------------------------------
            # CMD 4: detection vera su una cattura salvata, un giro e poi esce
            if args.zdf:  # offline: one frame is enough
                break
            #------------------------------------------------------------
            elapsed = time.perf_counter() - t0
            time.sleep(max(0.0, args.period - elapsed))

    except KeyboardInterrupt:
        print("\nStopped by user")


if __name__ == "__main__":
    main()