#!/usr/bin/env python3
"""Offline integration check: policies + real MuJoCo dynamics, without ROS or hardware.

The camera observations and hand contact are emulated. Objects are bookkeeping
entries, not rigid bodies attached to the hand. This checks the process logic,
reference geometry and numerical control; it does not validate a physical grasp.
"""

import argparse
from dataclasses import replace
import json

import numpy as np

from architecture.config import Config, load_config
from architecture.contracts import Detection, Detections, DROP, HOME, HOLD, PICK, HandFeedback
from architecture.hand_backend import SimulatedHand
from architecture.pgoal import Pgoal
from architecture.pmc import Pmc
from architecture.pmg import Pmg
from architecture.vmc_engine import VmcEngine


def run_check(config=None, duration=90., cycles=2, verbose=False, moving_target=False):
    config = config or Config(table_z=.0156)
    engine = VmcEngine(config, simulation=True)
    pmc, pgoal, pmg = Pmc(config), Pgoal(config), Pmg(config)
    # Slow the emulated fingers so several camera frames arrive during closure.
    hand = SimulatedHand(config.frame_id, speed=.02 if moving_target else .08)
    table_z = config.table_z if config.table_z is not None else .0156
    centers = [(0.627, .085, table_z+config.ball_radius), (.56, -.08, table_z+config.ball_radius)]
    first_center = centers[0]
    movement_start = None
    tracked_positions = set()
    if cycles not in (1, 2):
        raise ValueError("This scenario provides one or two synthetic objects")
    remaining, held = set(range(cycles)), None
    reference = None
    last_kind, last_cycles = None, 0
    events, max_torque, max_speed = [], 0., 0.
    feedback = hand.poll(1_000_000_000)
    pgoal.update_hand(feedback)
    next_camera = next_policy = next_hand = 0.
    sequence = 0
    for iteration in range(int(duration/config.timestep)):
        elapsed = iteration*config.timestep
        now = 1_000_000_000 + round(elapsed*1e9)
        if elapsed+1e-10 >= next_hand:
            feedback = hand.poll(now)
            pgoal.update_hand(feedback)
            next_hand += 1/config.hand_hz
            if feedback.holding and held is None:
                if not remaining:
                    raise AssertionError("Unexpected grasp with no object left")
                held = min(remaining, key=lambda i: np.linalg.norm(np.array(centers[i][:2])-reference.comparison[:2]))
                remaining.remove(held)
            elif held is not None and not feedback.holding and feedback.requested_width_m >= config.release_width-1e-6:
                held = None
        if elapsed+1e-10 >= next_camera:
            if moving_target and movement_start is not None and 0 in remaining:
                shift = min(.02, .01*max(0., elapsed-movement_start))
                centers[0] = (first_center[0]+shift, *first_center[1:])
            sequence += 1
            pmc.update(Detections(now, sequence, config.frame_id,
                       tuple(Detection(centers[i], .95-.05*i, config.ball_radius, i) for i in sorted(remaining)),
                       simulated=True))
            next_camera += .5
        policy_due = elapsed+1e-10 >= next_policy
        if policy_due:
            pgoal.update_selected(pmc.snapshot(now))
            reference = pgoal.step(now)
            next_policy += 1/config.policy_hz
        # Pgoal forwards feedback only to Pmg; VMC receives the motion reference.
        motion_reference = replace(reference, hand=HandFeedback(frame_id=config.frame_id))
        torques, kinematics = engine.step(now, motion_reference)
        max_torque = max(max_torque, float(np.max(np.abs(torques))))
        max_speed = max(max_speed, kinematics.tcp_speed)
        if not np.isfinite(torques).all() or not np.isfinite(engine.data.qpos).all():
            raise AssertionError("Non-finite numerical state")
        if policy_due:
            if (moving_target and movement_start is not None and reference.kind == PICK
                    and feedback.requested_width_m <= config.close_width+1e-6 and not feedback.holding
                    and reference.position[0] > first_center[0]+1e-6):
                np.testing.assert_allclose(kinematics.target, reference.position, atol=1e-12)
                tracked_positions.add(reference.position)
            pmg.update_reference(reference)
            pmg.update_kinematics(kinematics)
            command = pmg.step(now)
            if command is not None:
                if not hand.request(command, now):
                    raise AssertionError("Emulator rejected a fresh command")
                if moving_target and movement_start is None and command.width_m <= config.close_width+1e-6:
                    movement_start = elapsed
            if reference.kind != last_kind or pgoal.completed_cycles != last_cycles:
                event = dict(time_s=round(elapsed, 2), target={HOME: "HOME", PICK: "PICK", DROP: "DROP", HOLD: "HOLD"}[reference.kind],
                             cycles=pgoal.completed_cycles, reason=reference.reason)
                events.append(event)
                if verbose:
                    print(json.dumps(event), flush=True)
                last_kind, last_cycles = reference.kind, pgoal.completed_cycles
            if pmg.fault or pgoal.fault:
                raise AssertionError(pmg.fault or pgoal.fault)
            if pgoal.completed_cycles >= cycles:
                if moving_target and not tracked_positions:
                    raise AssertionError("No moving target reached VMC while G was closing")
                return dict(completed_cycles=pgoal.completed_cycles, simulated_time_s=round(elapsed, 2),
                            max_abs_vmc_torque_nm=round(max_torque, 4), max_tcp_speed_m_s=round(max_speed, 4),
                            tracking_updates_during_closure=len(tracked_positions),
                            scene=str(engine.scene), events=events,
                            scope="Offline policies, emulated camera/contact, MuJoCo arm dynamics; no ROS or hardware")
    raise AssertionError(f"Only {pgoal.completed_cycles}/{cycles} cycles in {duration}s; "
                         f"target={reference}; PAD={engine.pad_position()}; events={events}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--scene")
    parser.add_argument("--duration", type=float, default=90.)
    parser.add_argument("--cycles", type=int, choices=(1, 2), default=2)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--moving-target", action="store_true", help="Move the first ball while the emulated hand closes")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.scene:
        config = replace(config, scene=args.scene)
    print(json.dumps(run_check(config, args.duration, args.cycles, args.verbose, args.moving_target), indent=2))


if __name__ == "__main__":
    main()
