"""
Touch test helper: print the EEc (tool TCP) position in the robot base frame
computed by MuJoCo from the real joint states. Publishes NOTHING (does not move the robot).

Usage (PC GPU, venv vmc):
  python3 examples/thesis/eec_from_state.py --offset 0.244 --pB 0.7687 -0.0679 0.0702
"""

import argparse
import os
import time
from pathlib import Path

import mujoco
import numpy as np

JOINT_NAMES = [f"fr3_joint{i}" for i in range(1, 8)]
FLANGE_Z = 0.107  # fr3_link7 origin -> flange, same as H1


def build_model(offset):
    """Menagerie FR3 + site 'eec' on fr3_link7 at flange + offset (same as H1)."""
    menagerie = Path(os.environ.get("MUJOCO_MENAGERIE_PATH", "~/Scrivania/Tesi/mujoco_menagerie")).expanduser()
    spec = mujoco.MjSpec.from_file(str(menagerie / "franka_fr3" / "scene.xml"))
    link7 = spec.body("fr3_link7")
    link7.add_site(name="eec", pos=[0.0, 0.0, FLANGE_Z + offset])
    model = spec.compile()
    return model, mujoco.MjData(model)


def main():
    parser = argparse.ArgumentParser(description="EEc position from /joint_states (touch test)")
    parser.add_argument("--offset", type=float, default=0.244, help="flange -> TCP along z [m] (Desk)")
    parser.add_argument("--sub-topic", default="/robot1/franka/joint_states")  # [05/11] new driver (robot1)
    parser.add_argument("--pB", nargs=3, type=float, default=None,
                        help="marker position from the camera [m], to print the difference")
    parser.add_argument("--rate", type=float, default=2.0, help="prints per second")
    args = parser.parse_args()
    np.set_printoptions(precision=4, suppress=True)

    model, data = build_model(args.offset)
    qadr = {name: model.joint(name).qposadr[0] for name in JOINT_NAMES}
    p_B = None if args.pB is None else np.array(args.pB)

    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import JointState

    class EecPrinter(Node):
        def __init__(self):
            super().__init__("eec_from_state")
            self.last_print = 0.0
            self.create_subscription(JointState, args.sub_topic, self.on_state, 10)
            self.get_logger().info(f"Listening to {args.sub_topic}, offset = {args.offset} m")

        def on_state(self, msg):
            now = time.perf_counter()
            if now - self.last_print < 1.0 / args.rate:
                return
            self.last_print = now
            # copy joint positions by NAME (message order is not guaranteed)
            for name, pos in zip(msg.name, msg.position):
                if name in qadr:
                    data.qpos[qadr[name]] = pos
            mujoco.mj_kinematics(model, data)
            eec = data.site("eec").xpos.copy()
            line = f"EEc [m] = {eec}"
            if p_B is not None:
                d = eec - p_B
                line += f"   EEc - p_B = {d}  |d| = {np.linalg.norm(d) * 1000:.1f} mm"
            print(line, flush=True)

    rclpy.init()
    node = EecPrinter()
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
