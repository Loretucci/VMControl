# [NEW 29/10/2026] new file
"""Common tools for the thesis VMC scripts (H1, H3, ...).

- run_loop(): real-time loop, headless or with the MuJoCo passive viewer
- draw_sphere(), draw_segment(): extra geometry in the viewer (targets, springs)

Import from a script in the same folder:
    from vmc_common import run_loop, draw_sphere, draw_segment
"""

import time

import mujoco
import numpy as np


def draw_sphere(scene, pos, radius, rgba):
    """Add a sphere to the viewer scene (only drawn, no physics).
        Draw the virtual element"""
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=np.array([radius, 0.0, 0.0]),
        pos=np.asarray(pos, dtype=float),
        mat=np.eye(3).flatten(),
        rgba=np.asarray(rgba, dtype=np.float32),
    )
    scene.ngeom += 1


def draw_segment(scene, p_from, p_to, width, rgba):
    """Add a segment (thin capsule) between two points to the viewer scene."""
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        size=np.zeros(3),
        pos=np.zeros(3),
        mat=np.eye(3).flatten(),
        rgba=np.asarray(rgba, dtype=np.float32),
    )
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, width,
                         np.asarray(p_from, dtype=float), np.asarray(p_to, dtype=float))
    scene.ngeom += 1


def run_loop(model, data, 
             step_iteration, 
             duration, 
             headless=True,
             draw=None, 
             status=None, 
             print_period=0.5,                                          
             render_hz=30.0,                                            # How many time for each seocnd we update the Mujoco viewer
             wait_state=None,                                           # [NEW 05/11] real robot: lockstep on the incoming states
             wait_timeout=0.005):
    """Run step_iteration() in real time.

    duration       : seconds (<= 0 runs until Ctrl+C or until the viewer is closed)
    headless       : True -> no viewer (mandatory on the real-time control PC)
    draw(scene)    : optional, adds extra geometry to viewer.user_scn (targets, springs, ...)
    status()       : optional, returns a string printed every print_period seconds
    print_period   : defined in second: at each 0.5 s (of simulated time) we print the status line
    render_hz      : viewer refresh rate; 30 tme for seocnd  keep it low so rendering does not delay the control steps

    wait_state(timeout): [NEW 05/11, Omar's library update e4a9206] optional. With the real robot, a function that
                   waits up to `timeout` s for a NEW robot state, writes it into data and returns True (False if
                   none arrived). Then the loop runs in LOCKSTEP: exactly one step_iteration() per received state
                   (~1 kHz from the robot), torques published right after. Without it (pure simulation) the
                   loop follows the wall clock as before.

    The status line also reports the longest pause between two control steps since the last print
    ("max gap"): above ~100 ms the lab torque controller would apply zero torque.
    """
    dt = model.opt.timestep
    viewer_handle = None
    if not headless:
        from mujoco import viewer             # imported only when needed (not available/needed headless)
        viewer_handle = viewer.launch_passive(model, data)

    t_start = time.perf_counter()
    sim_time = 0.0
    next_print = 0.0
    last_render = -1.0
    last_steps_wall = 0.0
    max_gap = 0.0

    def keep_running():
        if viewer_handle is not None and not viewer_handle.is_running():
            return False
        
        return duration <= 0 or sim_time < duration   #Return TRUE if one of th two is true

    try:

        """Three exit from the loop:
            1. Ctrl + 
            2. If you close the viewer window of mujoco
            3. I we reach the end of simulation time. 
                NOTE: no safety exit for timing problems (long pauses, robot state no longer arriving).
                      The safety net is the torque controller timeout (100 ms -> zero torque). To be discussed with Omar. """
        
        while keep_running():
            wall_time = time.perf_counter() - t_start      # real time passed from the start
            if wait_state is not None:
                # [NEW 05/11] LOCKSTEP with the real robot: one control step per new robot state
                if wait_state(wait_timeout):
                    now = time.perf_counter() - t_start
                    max_gap = max(max_gap, now - last_steps_wall)    # pause since the previous state/step
                    step_iteration()
                    sim_time += dt
                    last_steps_wall = time.perf_counter() - t_start
                wall_time = time.perf_counter() - t_start
            else:
                # pure simulation: follow the wall clock (unchanged)
                if wall_time - sim_time > 0.1:                 # if the simulation falls behind (> 100 ms)
                    sim_time = wall_time                       # we bring it back to real time
                if sim_time < wall_time:
                    max_gap = max(max_gap, wall_time - last_steps_wall)   # pause since the last control steps
                    while sim_time < wall_time:
                        step_iteration()
                        sim_time += dt
                    last_steps_wall = time.perf_counter() - t_start

            # Viewer refresh at render_hz (not at every control step)
            if viewer_handle is not None and wall_time - last_render >= 1.0 / render_hz:
                with viewer_handle.lock():
                    viewer_handle.user_scn.ngeom = 0       # clear the extra geometry of the previous frame
                    if draw is not None:
                        draw(viewer_handle.user_scn)
                viewer_handle.sync()
                last_render = wall_time

            if status is not None and sim_time >= next_print:
                print(f"t = {sim_time:6.2f} s | {status()} | max gap: {1000 * max_gap:5.1f} ms")
                max_gap = 0.0
                next_print += print_period

            if wait_state is None:
                time.sleep(0.0002)                         # avoid using 100% CPU (in lockstep wait_state already waits)
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user (Ctrl+C).")
    finally:
        if viewer_handle is not None:
            viewer_handle.close()


# [NEW 06/11/2026] the viewer follows the real Robotiq 2F-140 (topic published by gripper_node.py)
class GripperFollower:
    """Subscribe to the real gripper opening and convert it to the model equality value q.

    ROS 2 / DDS subscriber (BEST_EFFORT, depth 1: only the latest value matters),
    own node + own thread, so Omar's RobotROSBridge is not touched.
    Create it AFTER bridge.start() (the bridge may initialise rclpy itself).

    Usage in a VMC script, inside step_iteration():
        if follower.q is not None:
            model.eq_data[gripper_eq_id, 0] = follower.q
    """

    OPEN_M, CLOSED_M = 0.136, 0.007   # model: q = 0 -> 136 mm, q = 0.7 -> 7 mm
    Q_MAX = 0.7

    def __init__(self, topic="/gripper/current_distance"):
        import atexit
        import threading
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from std_msgs.msg import Float64

        self._own_rclpy = not rclpy.ok()   # the robot bridge may have already initialised rclpy
        if self._own_rclpy:
            rclpy.init()
        self._stopped = False
        self.q = None                 # None until the first message arrives
        self.node = rclpy.create_node("gripper_follower")
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.node.create_subscription(Float64, topic, self._callback, qos)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self._thread = threading.Thread(target=self.executor.spin, daemon=True)
        self._thread.start()
        atexit.register(self.stop)    # clean ROS shutdown at exit (otherwise: "terminate called ..." core dump)

    def distance_to_q(self, d):
        """Linear map: opening d [m] -> finger_joint value q of the model (approximation, to check in the lab)."""
        q = self.Q_MAX * (self.OPEN_M - d) / (self.OPEN_M - self.CLOSED_M)
        return float(np.clip(q, 0.0, self.Q_MAX))

    def _callback(self, msg):
        self.q = self.distance_to_q(msg.data)

    def stop(self):
        """Stop the spin thread and destroy the node (safe to call more than once)."""
        if self._stopped:
            return
        self._stopped = True
        import rclpy
        self.executor.shutdown(timeout_sec=1.0)   # makes spin() return
        self._thread.join(timeout=1.0)
        self.node.destroy_node()
        if self._own_rclpy and rclpy.ok():        # shut rclpy down only if we started it
            rclpy.shutdown()
