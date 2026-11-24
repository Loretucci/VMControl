"""Behavior and fault checks; no ROS, serial port, or camera SDK required."""

from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from architecture.config import Config, load_config
from architecture.contracts import (Detection, Detections, DROP, HOLD, HOME, PICK,
                                    HandFeedback, Kinematics, Reference, SelectedTarget)
from architecture.pmc import Pmc
from architecture.pgoal import Pgoal
from architecture.pmg import Pmg

T = 10_000_000_000


def hand(now=T, **changes):
    return replace(HandFeedback(stamp_ns=now, available=True, activation=3, echo_ok=True), **changes)


def selected(now=T, **changes):
    return replace(SelectedTarget(stamp_ns=now, sequence=2, selection_id=20,
                                 center=(.62, .08, .0486), confidence=.95, valid=True), **changes)


def reference(now=T, **changes):
    return replace(Reference(now, 1, 100, "fr3_link0", PICK, True, (.62, .08, .0356),
                             (.62, .08, .0356), allow_close=True, hand=hand(now)), **changes)


def geometry(ref, now=None, **changes):
    return replace(Kinematics(now or ref.stamp_ns, ref.frame_id, ref.reference_id, True, True,
                              ref.position, ref.comparison, ref.position, 0.), **changes)


class SelectionTests(unittest.TestCase):
    def test_confirms_two_frames_and_keeps_object_when_confidence_changes(self):
        p = Pmc(Config())
        a, b = Detection((.62, .08, .05), .9), Detection((.55, -.08, .05), .7)
        p.update(Detections(T, 1, "fr3_link0", (a, b)))
        self.assertFalse(p.snapshot(T).valid)
        p.update(Detections(T+1, 2, "fr3_link0", (a, b)))
        before = p.snapshot(T+1)
        self.assertEqual(before.center, a.center)
        p.update(Detections(T+2, 3, "fr3_link0", (replace(a, confidence=.6), replace(b, confidence=.99))))
        self.assertEqual(p.snapshot(T+2).selection_id, before.selection_id)
        self.assertEqual(p.snapshot(T+2).center, a.center)
        self.assertFalse(p.snapshot(T+3_000_000_000).valid)
        self.assertEqual(p.snapshot(T+3_000_000_000).stamp_ns, T+2)

    def test_filters_unreachable_delivered_and_invalid_detections(self):
        p = Pmc(Config())
        objects = (Detection((.45, -.25, .05), .99), Detection((2., 0., .05), .99),
                   Detection((.6, 0., .05), float("nan")), Detection((.6, .1, .05), .9))
        for i in (1, 2):
            p.update(Detections(T+i, i, "fr3_link0", objects))
        self.assertEqual(p.snapshot(T+2).center, (.6, .1, .05))
        p.update(Detections(T+3, 3, "camera_frame", (Detection((.7, 0, .05), 1.),)))
        self.assertEqual(p.snapshot(T+3).stamp_ns, T+2)

    def test_camera_restart_needs_two_new_observations(self):
        p = Pmc(Config())
        a = Detection((.62, .08, .05), .9)
        p.update(Detections(T, 100, "fr3_link0", (a,)))
        p.update(Detections(T+1, 1, "fr3_link0", (a,)))
        self.assertFalse(p.snapshot(T+1).valid)
        p.update(Detections(T+2, 2, "fr3_link0", (a,)))
        self.assertTrue(p.snapshot(T+2).valid)


class GoalTests(unittest.TestCase):
    def setUp(self):
        self.p = Pgoal(Config())
        self.p.update_selected(selected())
        self.p.update_hand(hand())

    def test_pick_geometry_and_forwarded_feedback_keeps_original_stamp(self):
        r = self.p.step(T+100_000_000)
        self.assertEqual(r.kind, PICK)
        self.assertAlmostEqual(r.table_z, .0156)
        self.assertAlmostEqual(r.position[2], .0356)
        self.assertEqual(r.hand.stamp_ns, T)
        self.assertEqual(r.stamp_ns, T+100_000_000)
        self.assertFalse(self.p.step(T+600_000_000).valid)

    def test_occlusion_during_closing_preserves_pick_then_holding_selects_drop(self):
        start = self.p.step(T)
        now = T+3_000_000_000
        self.p.update_hand(hand(now, requested_width_m=.001, width_m=.08, command_id=1))
        frozen = self.p.step(now)
        self.assertEqual(frozen.kind, PICK)
        self.assertEqual(frozen.reference_id, start.reference_id)
        self.assertEqual(frozen.position, start.position)
        self.p.update_hand(hand(now+1, holding=True, object_status=2, requested_width_m=.001, width_m=.066))
        drop = self.p.step(now+1)
        self.assertEqual(drop.kind, DROP)
        self.assertNotEqual(drop.reference_id, start.reference_id)
        self.assertEqual(drop.position[:2], (.45, -.25))

    def test_new_positions_update_pick_while_fingers_close(self):
        start = self.p.step(T)
        for i, (x, width) in enumerate(((.63, .10), (.64, .08), (.66, .04)), 1):
            now = T+i*100_000_000
            self.p.update_hand(hand(now, requested_width_m=.001, width_m=width))
            self.p.update_selected(selected(now, center=(x, .08, .0486)))
            r = self.p.step(now)
            self.assertTrue(r.valid)
            self.assertEqual(r.kind, PICK)
            self.assertEqual(r.reference_id, start.reference_id)
            self.assertAlmostEqual(r.position[0], x)
            self.assertAlmostEqual(r.position[2], start.position[2])
            self.assertEqual(r.position, r.comparison)
            self.assertFalse(r.allow_close)

    def test_opening_and_pending_command_echo_do_not_change_motion_target(self):
        for i, requested_width in enumerate((.1, .001), 1):
            now = T+i*100_000_000
            self.p.update_hand(hand(now, requested_width_m=requested_width, width_m=.075, echo_ok=False))
            self.p.update_selected(selected(now, center=(.64+i*.01, .08, .0486)))
            r = self.p.step(now)
            self.assertTrue(r.valid)
            self.assertEqual(r.kind, PICK)
            self.assertAlmostEqual(r.position[0], .64+i*.01)
            self.assertAlmostEqual(r.position[2], .0356)
        self.p.update_hand(hand(now+1, fault=5, echo_ok=False))
        self.assertEqual(self.p.step(now+1).kind, HOLD)

    def test_tracking_resumes_after_occlusion_while_closure_continues(self):
        self.p.step(T)
        now = T+3_000_000_000
        self.p.update_hand(hand(now, requested_width_m=.001, width_m=.075))
        self.assertAlmostEqual(self.p.step(now).position[0], .62)
        self.p.update_selected(selected(now+1, center=(.66, .08, .0486), selection_id=21))
        self.p.update_hand(hand(now+1, requested_width_m=.001, width_m=.075))
        self.assertAlmostEqual(self.p.step(now+1).position[0], .66)

    def test_release_waits_for_aperture_and_requires_new_camera_after_completion(self):
        self.p.step(T)
        self.p.update_hand(hand(T+1, holding=True, width_m=.066, requested_width_m=.001))
        self.assertEqual(self.p.step(T+1).kind, DROP)
        self.p.update_hand(hand(T+2, width_m=.075, requested_width_m=.11))
        self.assertEqual(self.p.step(T+2).kind, DROP)
        self.p.update_hand(hand(T+3, width_m=.105, requested_width_m=.11))
        self.assertEqual(self.p.step(T+3).kind, HOME)
        self.assertEqual(self.p.completed_cycles, 1)
        self.assertEqual(self.p.step(T+4).kind, HOME)
        self.p.update_selected(selected(T+5, selection_id=21))
        self.assertEqual(self.p.step(T+5).kind, PICK)

    def test_lost_grasp_latches_hold_even_after_camera_recovers(self):
        self.p.step(T)
        self.p.update_hand(hand(T+1, holding=True, requested_width_m=.001, width_m=.066))
        self.p.step(T+1)
        self.p.update_hand(hand(T+2, requested_width_m=.001, width_m=.066))
        self.assertEqual(self.p.step(T+2).kind, HOLD)
        self.p.update_selected(selected(T+3))
        self.p.update_hand(hand(T+3))
        self.assertFalse(self.p.step(T+3).valid)
        self.p.reset_fault()
        self.p.update_selected(selected(T+4))
        self.assertTrue(self.p.step(T+4).valid)

    def test_camera_timeout_holds_but_missed_grasp_returns_home(self):
        self.p.step(T)
        now = T+3_000_000_000
        self.p.update_hand(hand(now))
        self.assertEqual(self.p.step(now).kind, HOLD)
        self.p.update_hand(hand(now+1, requested_width_m=.001, width_m=.01, command_id=20))
        self.assertEqual(self.p.step(now+1).kind, HOME)
        self.assertEqual(self.p.step(now+2).kind, HOME)


class GraspTests(unittest.TestCase):
    def setUp(self):
        self.p = Pmg(Config())

    def step(self, r, **kin_changes):
        self.p.update_reference(r)
        self.p.update_kinematics(geometry(r, **kin_changes))
        return self.p.step(r.stamp_ns)

    def test_close_requires_geometry_speed_and_matching_reference(self):
        for changes in ({"fingertips": (.9, .08, .0356)}, {"tcp_speed": .1}, {"reference_id": 99}):
            self.p = Pmg(Config())
            cmd = self.step(reference(), **changes)
            self.assertTrue(cmd is None or cmd.width_m == .1)
        self.p = Pmg(Config())
        self.assertEqual(self.step(reference()).width_m, .001)

    def test_retry_same_id_then_stop_retransmitting_after_echo(self):
        r = reference()
        cmd = self.step(r)
        self.assertIsNone(self.step(replace(r, stamp_ns=T+100_000_000, hand=hand(T+100_000_000))))
        retry = self.step(replace(r, stamp_ns=T+400_000_000, hand=hand(T+400_000_000)))
        self.assertEqual(retry.command_id, cmd.command_id)
        self.assertEqual(retry.stamp_ns, T+400_000_000)
        acknowledged = hand(T+800_000_000, command_id=cmd.command_id, requested_width_m=.001, width_m=.08)
        self.assertIsNone(self.step(replace(r, stamp_ns=T+800_000_000, hand=acknowledged)))

    def test_forwarding_stale_hand_in_fresh_reference_cannot_trigger_close(self):
        r = reference(T+1_000_000_000, hand=hand(T))
        self.assertIsNone(self.step(r))

    def test_restart_during_partial_closure_continues_closing(self):
        r = reference(hand=hand(width_m=.075, requested_width_m=.001), allow_close=False)
        self.assertEqual(self.step(r).width_m, .001)

    def test_releases_only_at_drop_and_maintains_grasp_during_motion(self):
        h = hand(holding=True, width_m=.066, requested_width_m=.001)
        r = reference(kind=DROP, hand=h, allow_release=True)
        self.assertEqual(self.step(r, fingertips=(.8, 0, .3)).width_m, .001)
        self.assertEqual(self.step(replace(r, stamp_ns=T+1)).width_m, .11)

    def test_close_timeout_requests_stop_and_latches(self):
        r = reference()
        self.step(r)
        now = T+6_000_000_000
        r = replace(r, stamp_ns=now, hand=hand(now, width_m=.06, requested_width_m=.001))
        self.assertTrue(self.step(r).stop)
        self.assertTrue(self.p.fault)

    def test_moving_target_does_not_reset_closing_or_its_timeout(self):
        initial = reference()
        first_command = self.step(initial)
        for i in (1, 2):
            now = T+i*2_000_000_000
            h = hand(now, width_m=.075, requested_width_m=.001, command_id=first_command.command_id)
            r = reference(now, reference_id=100+i, position=(.62+i*.01, .08, .0356),
                          comparison=(.62+i*.01, .08, .0356), hand=h, allow_close=False)
            command = self.step(r, fingertips=initial.position, tcp_speed=.1)
            self.assertEqual(command.width_m, .001)
            self.assertEqual(self.p.closing_since, T)
        now = T+6_000_000_000
        r = reference(now, reference_id=103, hand=hand(now, width_m=.075, requested_width_m=.001))
        self.assertTrue(self.step(r).stop)


class ConfigurationTests(unittest.TestCase):
    def test_default_json_and_invalid_inputs(self):
        self.assertEqual(load_config(Path(__file__).resolve().parents[1]/"config/default.json").stiffness, 1500.)
        for values in ({"table_z": float("nan")}, {"damping": -1}, {"force_setting": 0},
                       {"pad_offset": float("nan")}, {"pad_offset": -.262},
                       {"joint_limit_torque": (1,)}, {"target_yaw": float("nan")}):
            with self.assertRaises(ValueError):
                Config(**values)


if __name__ == "__main__":
    unittest.main()
