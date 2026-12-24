from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest

from terrain_forecast.preview import Preview, SHAPE
from trajectory_study.route import Route
from corridor_study import choice, paths
from . import region as r


def test_endpoint_position_heading_and_timing():
    route = Route(3.0, 0.38, -0.1)
    values = r.lattice()[::24]
    assert len(r.lattice()) == 11 * 3 * 9**3 - 9**3 and not r.lattice().flags.writeable
    full = r.curves(route, values)
    low = r.curves(route, values, stride=8)
    np.testing.assert_allclose(low.path, full.path[:, ::8], atol=1.0e-13)
    assert np.all(low.demand <= full.demand + 1.0e-12)
    theta, radius = values[:, 0], values[:, 1]
    xy = (
        r.mapped(route)
        - np.stack([np.cos(theta), np.sin(theta)], axis=1) * radius[:, None]
    )
    np.testing.assert_allclose(
        full.path[:, -1], np.column_stack([xy, theta]), atol=1.0e-13
    )
    assert not full.path[:, 0].any()
    for k in np.flatnonzero(full.demand < 5.66)[::5]:
        sc = paths.schedule(full, int(k))
        assert (
            np.max(
                sc.feedforward[:, 0]
                + abs(sc.feedforward[:, 1]) * paths.EFFECTIVE_HALF_TRACK
            )
            < 0.915
        )
        np.testing.assert_allclose(sc.poses[-1], full.path[k, -1], atol=1.0e-13)
    base = paths.geometry(route, values[:60, 2:])
    same = r.curves(
        route, np.column_stack([np.zeros(60), np.full(60, r.STANDOFF), values[:60, 2:]])
    )
    np.testing.assert_allclose(same.path, base.path, atol=1.0e-14)


def test_heading_derivative_and_mirror():
    route = Route(2.9, -0.15, 0.05)
    rows = np.array([[0.58, 1.24, 0.1, -0.3, 0.17], [-0.4, 1.25, -0.1, 0.07, 0.04]])
    a = r.curves(route, rows)
    b = r.curves(Route(2.9, 0.15, -0.05), rows * [-1, 1, -1, -1, -1])
    np.testing.assert_allclose(a.path, b.path * [1.0, -1.0, -1.0])
    for path in a.path:
        derivative = np.gradient(path[:, 1], path[:, 0], edge_order=2)
        assert np.max(abs(derivative - np.tan(path[:, 2]))) < 0.005
    np.testing.assert_allclose(
        r.post_margin(route, a.path), rows[:, 1] - 0.62, atol=0.01
    )
    path = a.path.copy()
    path[:, -2, :2] = r.mapped(route)
    assert np.all(r.post_margin(route, path) < 0.0)


def test_invalid_inputs():
    route = Route(3.0, 0.1, 0.03)
    for arr in (
        np.zeros((0, 5)),
        np.zeros((1, 6)),
        np.ones((1, 5)),
        np.full((1, 5), np.nan),
    ):
        with pytest.raises(ValueError):
            r.curves(route, arr)
    with pytest.raises(ValueError):
        r.curves(route, r.lattice()[:1], stride=5)
    with pytest.raises(ValueError):
        r.Region(0.3)


def test_missing_evidence_holds_and_harmless_terrain_preserves_goal():
    pytest.importorskip("cv2")
    route = Route(2.9, 0.0, 0.0)
    x = np.zeros(SHAPE, "f4")
    x[1] = 1.0
    frame = Preview(x, (0.0, 0.0, -0.4), 1000, "")
    mapper = SimpleNamespace(preview=frame, contour=None)
    cfg = choice.Settings(check_first=True)
    for planner in (r.Region(), r.Region(0.1)):
        fixed = planner(route, np.zeros(3), mapper, cfg)
        assert fixed.command is route
        missing = replace(frame, reason="bad_depth")
        a = planner(
            route, np.zeros(3), SimpleNamespace(preview=missing, contour=None), cfg
        )
        assert a.held and a.reason == "bad_depth"
    x[1] = 0.0
    assert r.Region()(route, np.zeros(3), mapper, cfg).held


def test_independent_pose_choice_when_a_ledge_overlaps_the_requested_stop():
    pytest.importorskip("cv2")
    route = Route(2.9, 0.0, 0.0)
    x = np.zeros(SHAPE, "f4")
    x[1] = 1.0
    x[0, 29:35, 34:42] = 0.13
    frame = Preview(x, (0.0, 0.0, -0.4), 1000, "")
    cfg = choice.Settings(
        reserve=0.05, speed=0.915, reward=9.0, levels=2, check_first=True
    )
    mapper = SimpleNamespace(preview=frame, contour=None)
    origin = np.zeros(3)
    assert choice.resolve("detour", route, origin, frame, cfg).held
    selected = r.Region()(route, origin, mapper, cfg)
    assert not selected.held and selected.changed
    assert selected.chosen_gap >= cfg.reserve and selected.original_gap < cfg.reserve
    assert 0 < selected.eligible < selected.candidates
    yaw, dist = selected.terminal
    pose = selected.command.poses[-1]
    assert yaw == pytest.approx(pose[2]) and pose[1] > 0.1
    assert np.linalg.norm(r.mapped(route) - pose[:2]) == pytest.approx(dist)
    x[0, 0:48, 12:42] = 0.13
    assert r.Region()(route, origin, mapper, cfg).held


def test_native_and_reference_route_choice():
    pytest.importorskip("_corridor_sweep")
    route = Route(2.9, 0.0, 0.0)
    x = np.zeros(SHAPE, "f4")
    x[1] = 1.0
    x[0, 29:35, 34:42] = 0.13
    mapper = SimpleNamespace(
        preview=Preview(x, (0.0, 0.0, -0.4), 1000, ""), contour=None
    )
    cfg = choice.Settings(
        reserve=0.05, speed=0.915, reward=9.0, levels=2, check_first=True
    )
    first = r.Region()(route, np.zeros(3), mapper, cfg)
    second = r.Region()(route, np.zeros(3), mapper, replace(cfg, native=True))
    assert first.terminal == second.terminal
    np.testing.assert_allclose(first.command.poses, second.command.poses)
