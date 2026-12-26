from types import SimpleNamespace
import numpy as np
import pytest

from . import response as r, replay
from .. import assessment, portable


def population(n=96):
    random = np.random.default_rng(9)
    past = random.uniform(-0.23, 0.23, size=(n, 4, 2)).repeat(5, axis=1)
    speed = past.repeat(3, axis=2) * random.uniform(0.85, 1.1, size=(n, 1, 6))
    gyro = (speed[:, :, 3:].mean(2) - speed[:, :, :3].mean(2)) * 0.7
    return r.Family.fit(past, gyro, speed / 0.14), past, gyro


def test_past_convolution_uses_no_unobserved_prehistory():
    commands = np.arange(40, dtype=float).reshape(1, 20, 2) * 0.01
    x = r.lags(commands)
    assert x.shape == (1, 20, 2 * r.TAPS)
    np.testing.assert_array_equal(x[0, 0, 2:], 0)
    np.testing.assert_array_equal(x[0, 12].reshape(-1, 2), commands[0, 4:13][::-1])
    later = commands.copy()
    later[:, 11:] = -0.7
    np.testing.assert_array_equal(r.lags(later)[:, :11], x[:, :11])


def test_integrals_use_end_clock_and_right_units():
    speed = np.full((20, 6), 1 / 0.14)
    yaw = np.full(20, 0.4)
    rates = r.tangential(yaw[None], speed[None])[0]
    np.testing.assert_allclose(r.increments(rates), np.tile([0.5, 0.2], (3, 1)))
    zero = np.zeros_like(rates)
    zero[:4] = 10
    assert not np.any(r.increments(zero))
    zero[9] = 1
    np.testing.assert_allclose(r.increments(zero)[:, 0], [0.06, 0.04, 0])


def test_spectral_filter_matches_independent_solve_and_reflection():
    family, x, y = population()
    p = family.prior(x[3])
    z = p.condition(y[3], mixture=False)
    a = p.response[:, 0]
    u = np.linalg.solve(a @ a.T + r.SIGMA[0] ** 2 * np.eye(20), y[3] - p.mean[:, 0])
    direct = p.mean + p.response @ (a.T @ u)
    np.testing.assert_allclose(z.rates[:, 1:], direct[:, 1:], atol=1e-10)
    np.testing.assert_allclose(z.rates[:, 0], y[3], atol=1e-12)
    reflected = family.prior(x[3, :, ::-1]).condition(-y[3])
    np.testing.assert_allclose(
        p.condition(y[3]).rates[..., r.COLUMNS] * r.FLIP, reflected.rates, atol=1e-9
    )


def test_offset_nuisance_cannot_imply_motion_at_rest():
    family, _, _ = population()
    stationary = family.prior(np.zeros((20, 2)))
    z = stationary.condition(np.full(20, 0.08))
    assert 0.0799 < z.offset < 0.0801 and z.noise < 0.001
    assert np.max(abs(z.rates[:, 0])) < 1e-5
    assert not z.rates[:, 1:].any()
    assert not stationary.gain().any()
    assert z.plausible


def test_mixture_adapts_to_a_noisier_history():
    f, p, g = population()
    prior = f.prior(p[7])
    precise = prior.condition(g[7] + 0.08)
    noisy = prior.condition(g[7] + 0.08 + np.tile([0.011, -0.011], 10))
    assert noisy.noise > 5 * precise.noise
    assert abs(noisy.offset - 0.08) < 0.005


def test_mask_and_saturation_never_become_motion():
    family, p, _ = population()
    prior = family.prior(p[0])
    assert not prior.visual(None, supported=False).supported
    with pytest.raises(ValueError):
        prior.visual(np.zeros((2, 3)), supported=True)
    y = prior.mean.copy()
    y[4, 4] = 3
    bad = r.Estimate(y)
    with pytest.raises(ValueError):
        bad.signals()
    pred = assessment.Forecast(np.zeros((1, 7, 4, 5)), np.zeros((1, 7)))
    read = portable.Review(pred, np.ones(7, bool), np.zeros(7))
    for estimate, reason in [
        (bad, "outside_limits"),
        (prior.visual(None, supported=False), "unsupported_registration"),
    ]:
        trial = replay.Trial("optical", read, estimate, read)
        assert not trial.eligible.any() and trial.status == reason
    assert read.supported.all()


def test_no_future_or_hidden_channel_argument():
    family, p, g = population()
    model = SimpleNamespace(family=family)
    with pytest.raises(ValueError):
        replay.recover(model, "neural", p[0], gyro=g[0])
    with pytest.raises(ValueError):
        replay.recover(model, "fixed", p[0], video=np.empty(0))
    with pytest.raises(ValueError):
        replay.recover(model, "population", p[0], gyro=g[0])
    with pytest.raises(TypeError):
        replay.recover(model, "mixture", p[0], encoder=np.zeros((20, 6)), gyro=g[0])
    with pytest.raises(TypeError):
        replay.recover(model, "mixture", p[0], plans=np.ones((7, 20, 2)), gyro=g[0])
    with pytest.raises(ValueError):
        family.prior(p[1, :19])
    with pytest.raises(ValueError):
        family.prior(p[1]).condition(g[1] * np.nan)


def test_second_geometric_gate_is_a_veto_even_at_exact_equality():
    level = dict(percent=1, positive_groups=199, rank=2, value=0.4)
    cut = dict(geometry=level, risk=level)
    thresholds = dict(mixture=cut, no_wheels=cut)
    pred = assessment.Forecast(
        np.zeros((1, 7, 4, 5)), np.array([[0.1, 0.1, 0.4, 0.2, 0.1, 0.2, 0.1]])
    )
    own = np.array([[0.1, 0.41, 0.1, 0.2, 0.2, 0.2, 0.1]])
    rigid = np.array([[0.4, 0.1, 0.1, 0.1, 0.2, 0.2, 0.1]])
    supported = np.ones((1, 7), bool)
    supported[0, -1] = False
    decisions = replay.compose("mixture", pred, own, supported, rigid, thresholds)
    np.testing.assert_array_equal(
        decisions["admitted"], [[False, False, False, True, True, True, False]]
    )
    with pytest.raises(ValueError):
        replay.compose("mixture", pred, own, supported, None, thresholds)
