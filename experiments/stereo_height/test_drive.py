"""Regenerate the first moving-camera image with no depth simulator."""

from dataclasses import replace

import numpy as np
import pytest

from . import drive as D, driving_score as score


def test_missing_frame_never_invents_observations(monkeypatch):
    c, opt = D.sim.course(826637, "test", 0)

    def fail(*a):
        raise AssertionError("renderer consulted during camera outage")

    monkeypatch.setattr(D.render.Renderer, "capture", fail)
    origin, pair = D.parked(c, replace(opt, lost=(0,)))
    assert not pair.any()
    survey = D.Survey(True, "", "", "depth", {}, None, {})
    plan, data = survey.plan(
        "single", c.route, origin, pair, D.sim.setup(False).settings
    )
    assert plan.held and not data["support"].any() and not data["raised"].any()


def test_pair_and_departure_match_and_no_simulated_depth(monkeypatch):
    recipe = dict(seed=826637, part="combined")
    row = dict(index=2)
    c, opt = D.sim.course(recipe["seed"], recipe["part"], row["index"])

    def fail(*a):
        raise AssertionError("used simulated depth")

    monkeypatch.setattr(D.sim.departure.sensor, "ideal", fail)
    origin, pair = D.parked(c, opt)
    x = dict(origin=origin, pair=pair)
    assert pair.any()
    score.check_input(recipe, row, x)
    x["pair"][1, 0, 0] ^= 1
    with pytest.raises(ValueError, match="camera departure"):
        score.check_input(recipe, row, x)


def test_pairs_include_development_winner():
    spec = score.comparison()
    assert set(spec.arms) == set(D.ARMS)
    for method in D.measure.ARMS:
        assert (method, "tuned") in spec.pairs
    assert ("depth", "frozen") in spec.pairs
    a, b = {}, {}
    x = {k: np.ones(2) for k in (*D.original.EXTRA, "poses", "gyro", "up", "pair")}
    row = dict(
        index=1,
        arms={D.original.METHOD: dict(summary=dict(knots_m=None), fingerprint="f")},
        views="v",
    )
    score.reference.check_pair(a, b, x, row, spec.observation)
    x["pair"][1] = 0
    with pytest.raises(ValueError, match="unpaired"):
        score.reference.check_pair(a, b, x, row, spec.observation)
