import numpy as np
import pytest

from .test_signals import fixture
from .signals import PRIMARY, Perturbations, observe
from .evidence import channels, fit_filter, statistics, Checks, odds
from .metrics import limit, selection


def test_identical_history_keeps_both_classical_scores_and_no_future():
    past = fixture(128)
    z = Perturbations.draw(128, 1024)
    healthy = observe(past, z, "healthy")
    coefficients = fit_filter(healthy)
    signal = channels(healthy, coefficients)
    assert signal.shape == (128, 20, 20)
    shifted = observe(past, z, "frozen")
    x = channels(shifted, coefficients)
    np.testing.assert_array_equal(signal[:, :10], x[:, :10])
    distribution = [
        statistics(channels(observe(past, z, k), coefficients)) for k in PRIMARY
    ]
    table = np.vstack(distribution)
    y = np.arange(5).repeat(128)
    c = Checks.fit(table, y)
    observed = c.scores(distribution[0])
    assert set(observed) == {"discriminant", "residual"}
    for name, v in c.scores(distribution[0][:1]).items():
        assert np.all(np.isfinite(observed[name]))
        np.testing.assert_allclose(v, observed[name][:1], rtol=1e-8)
    with pytest.raises(ValueError):
        fit_filter(
            type(healthy)(healthy.actions, healthy.encoder[:, :19], healthy.gyro)
        )
    with pytest.raises(ValueError):
        Checks.fit(table, y * 0)
    with pytest.raises(ValueError):
        Checks.fit(table, y, shrink=0)
    with pytest.raises(ValueError):
        channels(healthy, coefficients[:, 1:])


def test_signed_limits_ties_and_nominal_alert_budget():
    x = np.arange(3072, dtype=float) - 3300
    value = limit(x)
    assert value == x[3042] and np.sum(x > value) == 29
    assert limit(np.full(128, -3.0)) == -3.0
    d = np.tile(x, (5, 1))
    d[1:] = 1.0
    s = selection(d)
    assert s["false_alert"] == pytest.approx(29 / 3072)
    assert s["detection"] == 1
    with pytest.raises(ValueError):
        limit(x[:30])
    with pytest.raises(ValueError):
        limit(x * np.nan)


def test_odds_and_small_sample_rejection():
    z = np.full((4, 5), 1e5)
    z[1, 0] -= 10
    score = odds(z)
    assert score[0] == pytest.approx(np.log(4))
    assert score[1] == pytest.approx(np.log(4) + 10)
    with pytest.raises(ValueError):
        odds(z[:, 1:])
