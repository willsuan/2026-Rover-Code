import math

import numpy as np
import pytest

from rover_replay.clock import Stamp
from rover_replay.geometry import Pose
from rover_replay.planning import Terrain
from rover_replay.ranging import Scan, X
from rover_replay.records import Profile
from rover_replay.scan_map import ScanMap


def fixture(pose=Pose(4.0, 4.0, 0.0)):
    height = np.zeros((90, 90))
    exclusions = np.zeros_like(height, bool)
    exclusions[60, 40] = True
    grid = Terrain(height, exclusions, 0.1, (0.0, 0.0), 0.85)
    return pose, ScanMap(grid, Profile.read(), 1)


def scan(ms, distance=8.0, epoch=1):
    d = np.full(X.shape, 8.0)
    d[0] = distance
    return Scan(Stamp(epoch, ms, 1), d)


def test_hits_can_only_add_to_prior_and_clear_requires_new_views():
    p, m = fixture()
    assert m.consume(0, scan(0), p) is None
    hit = m.consume(120, scan(120, 2.0), p)
    assert hit.exclusions[40, 60] and hit.exclusions[60, 40]
    assert not m.prior.exclusions[40, 60]
    assert np.all(hit.blocked[m.prior.blocked])
    assert m.consume(140, scan(120, 2.0), p) is None and m.updates == 2
    assert m.masks(5000)[0][40, 60]  # Time alone cannot clear a return.
    for ms in (5160, 5280):
        assert m.consume(ms, scan(ms), p) is None
        assert m.masks(ms)[0][40, 60]
    restored = m.consume(5400, scan(5400), p)
    assert np.array_equal(restored.exclusions, m.prior.exclusions)
    assert m.masks(5400)[1][40, 60] and m.masks(6000)[2][40, 60]


def test_occlusion_and_exposure_orientation():
    _, m = fixture()
    p = Pose(4.0, 4.0, math.pi / 2)
    m.consume(18, scan(0, 1.5), p)
    occupied, free, unknown = m.masks(20)
    assert occupied[55, 40] and free[48, 40] and unknown[58, 40]
    assert np.all(occupied.astype(int) + free + unknown == 1)
    assert m.summary(20)["extra"] == 1


def test_near_boundary_does_not_wrap_and_max_range_is_not_a_hit():
    _, m = fixture()
    p = Pose(0.3, 4.0, math.pi)
    assert m.consume(0, scan(0, 2.0), p) is None
    assert m.consume(120, scan(120, 7.99), p) is None
    assert m.summary(120)["extra"] == 0


def test_decline_changed_repeated_order_incomplete_and_stale_scans():
    p, m = fixture()
    m.consume(20, scan(20), p)
    bad = scan(40)
    bad.metres[4] = np.nan
    for now, s in (
        (40, scan(20, 2.0)),
        (40, scan(19)),
        (40, bad),
        (140, scan(40)),
        (40, scan(60)),
        (40, scan(40, epoch=2)),
    ):
        with pytest.raises(ValueError):
            m.consume(now, s, p)
    assert m.updates == 1 and m.revisions == 0


@pytest.mark.parametrize("layout", ["near", "ridge", "bend", "double"])
def test_detours_are_eligible_only_with_independent_arrival(layout):
    from rover_replay.route_trial import run_route

    old = run_route(211, layout=layout).summary
    result = run_route(211, layout=layout, mapping=True)
    s = result.summary
    assert old["reason"] == "clearance" and not old["contact"]
    assert s["verified"] and s["independent_in_band"] and s["detours"] > 0
    assert not any(
        s[k] for k in ("false_green", "blind_ticks", "resume_ticks", "contact")
    )
    assert s["map"]["peak_extra"] > 0
    assert all(
        x["waypoints"][-1] == result.plan["waypoints"][-1]
        for x in result.plan["revisions"]
    )


@pytest.mark.parametrize("layout", ["wall", "terminal"])
def test_no_detour_never_claims_completion(layout):
    from rover_replay.route_trial import run_route

    s = run_route(211, layout=layout, mapping=True).summary
    assert not s["verified"] and s["reason"] == "no_detour" and s["rest_ms"] is not None
    assert not s["contact"] and not s["resume_ticks"]


def test_mapping_replay_excludes_test_oracle():
    from rover_replay.route_trial import run_route
    from rover_replay.tape import Tape, play
    from rover_replay.records import parse

    t = Tape()
    result = run_route(211, layout="double", mapping=True, capture=t)
    raw = t.data(result.journal)
    assert play(raw, Profile.read()) == result.journal
    assert not any(
        x in raw
        for x in (
            b'"layout"',
            b'"unsurveyed"',
            b'"obstacles"',
            b'"detours"',
            b'"ground_truth"',
        )
    )
    original = Tape()
    run_route(211, layout="none", mapping=True, capture=original)
    assert parse(original.lines[0]) == parse(t.lines[0])


@pytest.mark.parametrize("fault", ["frozen_scan", "coverage", "host", "bus", "cancel"])
def test_mapping_does_not_mask_a_new_veto(fault):
    from rover_replay.route_trial import run_route

    s = run_route(211, fault, layout="ridge", mapping=True).summary
    assert s["trigger_ms"] is not None and not s["verified"]
    assert s["hold_ms"] is not None and not s["resume_ticks"] and not s["blind_ticks"]


def test_detour_weight_preserves_the_blocked_set():
    p, m = fixture()
    layer = m.consume(0, scan(0, 2.0), p)
    low = layer.weights(1.0, 1.85, 0.0)
    high = layer.weights(1.0, 1.85, 10.0)
    assert np.array_equal(np.isinf(low), np.isinf(high))
    assert np.all(low <= high) and np.any(low < high)
    for bad in (-1.0, float("inf"), 51.0):
        with pytest.raises(ValueError):
            layer.weights(1.0, 1.85, bad)


def test_replanning_cannot_extend_a_grant_or_replace_the_prior():
    from rover_replay.navigation import Navigator, fixture_graph

    p, m = fixture()
    nav = Navigator(m.prior)
    nav.start(0, "g", p, (7.5, 4.0), fixture_graph(), timeout_ms=200)
    changed = m.consume(0, scan(0, 2.0), p)
    assert nav.revise(120, p, changed, reserve_weight=10.0)
    assert nav.goal == "g"
    assert nav.update(200, p, fixture_graph(), "ok").state == "deadline"
    with pytest.raises(ValueError, match="no_active_plan"):
        nav.revise(220, p, m.prior)
    nav = Navigator(m.prior)
    nav.start(0, "b", p, (7.5, 4.0), fixture_graph())
    removed = Terrain(
        m.prior.elevation, np.zeros_like(m.prior.exclusions), 0.1, (0.0, 0.0), 0.85
    )
    with pytest.raises(ValueError, match="changed_prior"):
        nav.revise(10, p, removed)
