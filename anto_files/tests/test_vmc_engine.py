"""Headless MuJoCo dynamics and measured-arm isolation; no ROS or hardware."""

from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from architecture.config import Config
from architecture.contracts import DROP, HOLD
from architecture.vmc_engine import VmcEngine, resolve_scene
from check_architecture import run_check
from test_policies import T, hand, reference


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = Config(table_z=.0156)
        try:
            resolve_scene(cls.config)
        except FileNotFoundError as exc:
            raise unittest.SkipTest(str(exc))

    def test_measured_robot_state_is_never_integrated(self):
        e = VmcEngine(self.config, simulation=False)
        q, dq = e.data.qpos[e.arm_q].copy(), np.linspace(.001, .007, 7)
        for i in range(400):
            now = T+i*1_000_000
            e.set_robot_state(q, dq, now)
            model_q, model_dq = e.data.qpos.copy(), e.data.qvel.copy()
            tau, k = e.step(now, reference(now))
            np.testing.assert_array_equal(e.data.qpos, model_q)
            np.testing.assert_array_equal(e.data.qvel, model_dq)
            self.assertTrue(k.reference_valid)
            self.assertTrue(np.isfinite(tau).all())
        stale_tau, stale_k = e.step(T+2_000_000_000, reference(T+2_000_000_000))
        np.testing.assert_array_equal(stale_tau, np.zeros(7))
        self.assertFalse(stale_k.robot_valid)

    def test_real_mode_uses_reference_validity_without_reading_gripper_feedback(self):
        e = VmcEngine(self.config, simulation=False)
        e.set_robot_state(e.data.qpos[e.arm_q], np.zeros(7), T)
        for r in (reference(simulated=True), reference(valid=False), reference(kind=HOLD),
                  reference(now=T-1_000_000_000)):
            _, k = e.step(T, r)
            self.assertFalse(k.reference_valid)
        # Pgoal owns grasp validity. Its valid DROP must not require a G input.
        _, k = e.step(T, reference(kind=DROP, hand=hand(available=False, simulated=True)))
        self.assertTrue(k.reference_valid)

    def test_pad_distance_is_total_262_mm_and_independent_of_model_fingers(self):
        e = VmcEngine(self.config, simulation=False)
        q = e.data.qpos[e.arm_q].copy()
        q[1] += .2  # Also check a tilted tool: the offset is rigid in its frame.
        e.set_robot_state(q, np.zeros(7), T)
        tcp = e.data.site_xpos[e.tcp_id].copy()
        rotation = e.data.site_xmat[e.tcp_id].reshape(3, 3)
        link7 = e.model.body("fr3_link7").id
        flange = e.data.xpos[link7] + rotation @ [0., 0., .107]
        before = e.pad_position()
        np.testing.assert_allclose(rotation.T @ (before-flange), [0., 0., .262], atol=1e-12)
        np.testing.assert_allclose(rotation.T @ (before-tcp), [0., 0., .018], atol=1e-12)
        for name, value in (("finger_joint", .7), ("left_inner_finger_joint", .3),
                            ("right_inner_finger_joint", -.3)):
            e.data.qpos[int(e.model.joint(name).qposadr[0])] = value
        mujoco.mj_forward(e.model, e.data)
        np.testing.assert_allclose(e.pad_position(), before, atol=1e-12)

    def test_spring_targets_place_the_fixed_pad_at_the_desired_position(self):
        e = VmcEngine(self.config)
        r = reference()
        e.step(T, r)
        target_tcp = e.targets[0].state(e.model, e.data).position - e.orientation @ (e.local[0]-e.tcp_local)
        target_pad = target_tcp + e.orientation @ e.pad_from_tcp_local
        np.testing.assert_allclose(target_pad, r.position, atol=1e-12)
        np.testing.assert_allclose(e.tcp_local, [0., 0., .107+.244], atol=1e-12)

    def test_two_pick_and_place_cycles_with_actual_arm_dynamics(self):
        report = run_check(self.config, duration=40., cycles=2)
        self.assertEqual(report["completed_cycles"], 2)
        self.assertLess(report["simulated_time_s"], 40.)
        self.assertTrue(np.isfinite(report["max_abs_vmc_torque_nm"]))

    def test_moving_ball_updates_vmc_while_hand_closes(self):
        report = run_check(self.config, duration=40., cycles=1, moving_target=True)
        self.assertEqual(report["completed_cycles"], 1)
        self.assertGreaterEqual(report["tracking_updates_during_closure"], 2)

    def test_virtual_springs_can_be_drawn_without_changing_physics(self):
        e = VmcEngine(self.config)
        e.step(T, reference())
        before = e.data.qpos.copy()
        scene = mujoco.MjvScene(e.model, maxgeom=50)
        e.draw(scene)
        self.assertEqual(scene.ngeom, 8)
        np.testing.assert_array_equal(e.data.qpos, before)
        self.assertTrue(all(np.isfinite(scene.geoms[i].pos).all() for i in range(scene.ngeom)))


if __name__ == "__main__":
    unittest.main()
