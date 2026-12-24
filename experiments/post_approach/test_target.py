"""A rejected survey never falls through to a blind drive."""

from types import SimpleNamespace
import numpy as np
import pytest

from corridor_study import choice, paths
from terrain_forecast.preview import Preview, SHAPE
from trajectory_study.route import Route

from . import target as u, region


def open_map():
    pytest.importorskip("cv2")
    values = np.zeros(SHAPE, "f4")
    values[1] = 1.0
    return SimpleNamespace(
        preview=Preview(values, (0.0, 0.0, -0.4), 1000, ""), contour=None
    )


def choose(route, xy, *, flexible, label="", widen=0.0):
    policy = u.Target(xy, label, flexible=flexible, widen=widen)
    return policy(
        route, np.zeros(3), open_map(), choice.Settings(check_first=True, levels=1)
    )


@pytest.mark.parametrize("adjust", [(-0.05, -0.05), (0.07, 0.15)])
def test_reanchored_route_retains_tracking_clock_and_coast(adjust):
    route = Route(2.8, 0.18, -0.105)
    xy = tuple(map(float, region.mapped(route) + adjust))
    fixed = choose(route, xy, flexible=False)
    alt = choose(route, xy, flexible=True)
    intended = Route(xy[0] - u.AIM, xy[1], route.bow)
    assert not fixed.held and fixed.terminal == (0.0, u.AIM)
    assert isinstance(fixed.command, paths.Scheduled)
    np.testing.assert_array_equal(fixed.command.poses, alt.command.poses)
    for i in range(0, paths.MOVING, 2):
        base = np.array([0.04, 0.03, -0.1])
        orig = intended.target(i, base)
        picked = fixed.command.target(i, base)
        np.testing.assert_allclose(picked.path, orig.path, atol=1e-13)
        np.testing.assert_allclose(picked.rates, orig.rates, atol=1e-13)


def test_beyond_route_generator_is_still_a_possible_vision_goal():
    route = Route(3.13, 0.42, -0.02)
    xy = (4.55, 0.525)
    fixed = choose(route, xy, flexible=False)
    assert fixed.held and fixed.reason == "outside_route_family"
    flex = choose(route, xy, flexible=True)
    assert not flex.held
    x, y, yaw = flex.command.poses[-1]
    theta, r = flex.terminal
    np.testing.assert_allclose(
        xy, [x + r * np.cos(yaw), y + r * np.sin(yaw)], atol=1e-12
    )
    assert abs(theta - yaw) < 1e-10 and abs(r - u.AIM) <= 0.036
    assert flex.chosen_gap >= 0.08


def test_no_default_if_survey_expires_or_leaves_search_window():
    route = Route(3.0, 0.1, 0.11)
    for direction in (-1, 1):
        xy = (4.29, 0.1 + direction * 0.361)
        refused = choose(route, xy, flexible=True)
        assert refused.held and refused.reason == "map_disagreement"
    expired = choose(route, None, flexible=True, label="expired_survey")
    assert expired.held and expired.reason == "expired_survey"


def test_reject_bad_inputs_before_the_planner():
    for options in [
        dict(xy=None),
        dict(xy=(3.8,)),
        dict(xy=(np.nan, 0.1)),
        dict(xy=(4.25, 0.18), why="stale"),
        dict(xy=(4.25, 0.18), aim=2.0),
        dict(xy=(4.25, 0.18), widen=-0.03),
        dict(xy=(4.25, 0.18), flexible=1),
    ]:
        with pytest.raises(ValueError):
            u.Target(**options)
