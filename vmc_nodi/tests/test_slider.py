import numpy as np
import pytest

from mujoco_vmc import (
    TraversalOrder,
    VirtualSlider,
    project_point_onto_segment,
)


def test_project_point_onto_segment():
    p_start = np.array([0.0, 0.0, 0.0])
    p_end = np.array([1.0, 0.0, 0.0])

    # Point directly above midpoint
    query = np.array([0.5, 0.2, 0.0])
    proj, t, dist = project_point_onto_segment(query, p_start, p_end)
    assert np.allclose(proj, [0.5, 0.0, 0.0])
    assert np.isclose(t, 0.5)
    assert np.isclose(dist, 0.2)

    # Point before start (should clamp to start)
    query_before = np.array([-0.5, 0.0, 0.0])
    proj, t, dist = project_point_onto_segment(query_before, p_start, p_end)
    assert np.allclose(proj, p_start)
    assert np.isclose(t, 0.0)

    # Point after end (should clamp to end)
    query_after = np.array([1.5, 0.0, 0.0])
    proj, t, dist = project_point_onto_segment(query_after, p_start, p_end)
    assert np.allclose(proj, p_end)
    assert np.isclose(t, 1.0)


def test_virtual_slider_once_mode_halts_at_last_waypoint():
    waypoints = [
        np.array([0.0, 0.0, 0.0]),
        np.array([0.5, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
    ]
    # Default order is now TraversalOrder.ONCE
    slider = VirtualSlider(waypoints, speed=1.0, order=TraversalOrder.ONCE)
    assert np.allclose(slider.pos, waypoints[0])
    assert not slider.is_finished

    # Step simulation until arrival at end
    dt = 0.05
    for _ in range(50):
        pos, vel = slider.step(dt)

    assert np.allclose(pos, waypoints[-1], atol=1e-3)
    assert np.allclose(vel, np.zeros(3))
    assert slider.is_finished

    # Further stepping does not loop or move past the final waypoint
    pos2, vel2 = slider.step(dt)
    assert np.allclose(pos2, waypoints[-1], atol=1e-3)
    assert np.allclose(vel2, np.zeros(3))


def test_virtual_slider_update_endpoints_and_snap():
    waypoints = [
        np.array([0.0, 0.0, 0.0]),
        np.array([0.5, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
    ]
    slider = VirtualSlider(waypoints, speed=1.0, order=TraversalOrder.ONCE)

    # Move halfway along first segment
    slider.step(0.25)
    assert np.isclose(slider.pos[0], 0.25)

    # Dynamically update the first and last waypoints
    new_first = np.array([0.0, 0.2, 0.0])
    new_last = np.array([1.5, 0.0, 0.0])
    slider.update_endpoints(first_pos=new_first, last_pos=new_last, snap_to_closest=True)

    # Verify first and last waypoints were updated
    assert np.allclose(slider.waypoints[0], new_first)
    assert np.allclose(slider.waypoints[-1], new_last)

    # Verify slider position snapped to the closest point on the new path
    # Segment 0 is from [0, 0.2, 0] to [0.5, 0, 0].
    # Line equation: (0.5-0) * t, 0.2*(1-t).
    # Since query was [0.25, 0, 0], closest point on this segment has t ~ 0.53
    # Distance should be small, and pos should be on segment 0
    seg_v = slider.waypoints[1] - slider.waypoints[0]
    proj, _, _ = project_point_onto_segment(slider.pos, slider.waypoints[0], slider.waypoints[1])
    assert np.allclose(slider.pos, proj)

    # Motion resumes towards destination
    slider.step(0.1)
    assert slider.vel[0] > 0.0

