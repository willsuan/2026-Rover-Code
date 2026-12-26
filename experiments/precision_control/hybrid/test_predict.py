"""Causal forecast tests without rendering, hidden state or fitted weights on disk."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from . import predict as P, screen as S


def signals():
    rng = np.random.default_rng(983)
    commands = rng.uniform(-0.5, 0.7, (82, 2)).astype("f4")
    motion = rng.uniform(-0.2, 0.35, (82, 3)).astype("f4")
    supported = np.ones(82, bool)
    supported[11:20] = False
    active = np.ones(82, bool)
    return commands, motion, supported, active


@pytest.mark.parametrize("name", ["fixed", "identified", "blend"])
def test_mean_matches_the_controller_on_every_prefix(name):
    u, v, _, _ = signals()
    at = 11
    h = P.prefix(u[:at], v[:at])
    bank = P.R.condition(h, fixed=name == "fixed")
    model = P.Forecast(name, u[:at], v[:at])
    for i in range(1, P.MAXIMUM + 1):
        k = at + i - 1
        prior = float(v[k, 0])
        expected = bank.means(u[None, at : k + 1])[0, -1].mean()
        if name == "blend":
            expected = 0.5 * (expected + prior)
        expected = np.clip(expected, prior - P.LIMIT, prior + P.LIMIT)
        assert model.advance(i, u[k], v[k]) == pytest.approx(expected, abs=1e-12)
    with pytest.raises(ValueError):
        model.advance(10, u[20], v[20])


@pytest.mark.parametrize("method", P.METHODS)
def test_only_completed_requests_and_rates_can_change_current_estimates(method):
    inputs = signals()
    values, ok = S.forecast(method, 12, *inputs)
    assert ok
    changed = deepcopy(inputs)
    changed[0][15:] *= -1
    changed[1][15:] *= -1
    other, _ = S.forecast(method, 12, *changed)
    assert np.array_equal(values[:4], other[:4])
    assert np.array_equal(values[:, 1:], inputs[1][11:20, 1:])
    assert abs(values[:, 0] - inputs[1][11:20, 0]).max() <= P.LIMIT + 1e-7
    inputs[3][16:] = False
    inhibited, _ = S.forecast(method, 12, *inputs)
    assert np.array_equal(inhibited[5:], inputs[1][16:20])
    inputs[2][10] = False
    unsupported, ok = S.forecast(method, 12, *inputs)
    assert not ok and np.array_equal(unsupported, inputs[1][11:20])


def test_supported_clock_requires_recent_and_adequate_adjacent_support():
    assert not P.available(np.ones(7, bool))
    assert P.available(np.ones(8, bool))
    valid = np.ones(20, bool)
    valid[-4:-1] = False
    assert not P.available(valid)
    valid[-4] = True
    assert P.available(valid)
    with pytest.raises(ValueError):
        P.available(np.ones(21, bool))


def test_gyro_conditioning_uses_the_difference_of_side_covariances():
    # Positive yaw suggests a faster right side if that is the uncertain side.
    cov = np.array([[[0.0]], [[0.04]]])
    mean = np.zeros((2, 1))
    expected = 0.01 * 0.1 / (0.01 + P.NOISE**2)
    assert P.update(mean, cov, np.array([0.1])) == pytest.approx(expected)
    assert P.update(mean, cov[::-1], np.array([-0.1])) == pytest.approx(expected)
    assert P.update(mean, np.repeat(cov[1:], 2, axis=0), np.array([0.1])) == 0
    assert P.update(mean, cov, np.array([100])) < 4 * expected


def test_a_failed_forecast_cannot_be_reused():
    u, v, _, _ = signals()
    f = P.Forecast("conditioned", u[:11], v[:11])
    with pytest.raises(ValueError):
        f.advance(2, u[11], v[11])
    with pytest.raises(ValueError, match="aborted"):
        f.advance(1, u[11], v[11])


def test_shadow_errors_have_a_common_physical_origin_and_exclude_first_receipt():
    true = np.zeros((10, 3))
    true[:, 0] = np.arange(10) * 0.04 + 5
    true[:, 1] = -2
    velocity = np.zeros((9, 3))
    velocity[:, 0] = 0.4
    velocity[-1, 0] = 0.5
    assert S.errors(velocity, true) == pytest.approx((0, 0, 0, 0.01), abs=1e-12)
    assert S.measure(0, list(range(12, 20)), 0, {})[:5] == [0, 1200, 1, 0, 0]


def test_tails_and_both_clock_groups_can_veto_a_smaller_average():
    def errors(v):
        return {k: dict(mean=v, p95=v) for k in S.KEYS}

    methods = {m: errors(2) for m in P.METHODS}
    methods.update(native=errors(1), identified=errors(0.5), conditioned=errors(0.2))
    groups = {
        name: dict(methods=deepcopy(methods)) for name in ("all", "earlier", "overlap")
    }
    assert S.choose(groups)[1] == "conditioned"
    groups["overlap"]["methods"]["conditioned"]["last_m"]["mean"] = 1.01
    assert S.choose(groups)[1] == "identified"
    groups["all"]["methods"]["identified"]["last_m"]["p95"] = 1.0
    assert S.choose(groups) == ([], "native")


def test_development_screen_belongs_to_the_original_combined_archive():
    key = S.release(S.OUT, verify=True)
    source = S.parse((S.first.HERE / S.first.JSON).read_bytes())
    doc = S.parse((S.OUT / S.JSON).read_bytes())
    assert key == "7c04ab7cee9e0dee09bbde4b81d2c4fbef14a6eefdc62fd27a05da3199d3293a"
    assert doc["selected"] == "conditioned"
    assert doc["manifest"] == source["origin"]["manifests"]["combined"]
