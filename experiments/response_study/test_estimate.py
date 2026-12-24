import numpy as np
import pytest

from rover_dynamics.observations import History
from . import estimate as e


def history(batch=3):
    rng = np.random.default_rng(78)
    u = rng.uniform(-0.7, 0.7, (batch, 20, 2))
    # Tap the exact response at two different effective delays.
    tau = np.array([0.09, 0.24])
    alpha = 1.0 - np.exp(-0.02 / tau)
    act = u.repeat(5, axis=1)
    act[:, :, 1] = np.pad(act[:, :, 1], ((0, 0), (8, 0)))[:, :100]
    prior = np.zeros((batch, 2))
    side = []
    for i in range(100):
        prior = prior + alpha * (act[:, i] - prior)
        if i % 5 == 4:
            side.append(prior.copy())
    side = np.stack(side, axis=1)
    return History(
        u, side.repeat(3, axis=2) / 0.14, 0.62 * (side[:, :, 1] - side[:, :, 0])
    )


def test_recent_excitation_identifies_delay_and_gain():
    h = history(12)
    fit = e.infer(h)
    np.testing.assert_allclose(fit.weight.sum(-1), 1.0, atol=1e-8)
    np.testing.assert_allclose(
        fit.statistics[:, :, 0], np.tile([0.0, 0.16], (12, 1)), atol=0.012
    )
    np.testing.assert_allclose(
        fit.statistics[:, :, 2], np.tile([0.09, 0.24], (12, 1)), atol=0.025
    )
    assert np.max(abs(fit.statistics[:, :, 4] - 1)) < 0.025
    silent = e.infer(
        History(
            np.zeros_like(h.actions), np.zeros_like(h.encoder), np.zeros_like(h.gyro)
        )
    )
    assert silent.statistics[:, :, 1].min() > 0.04
    assert silent.statistics[:, :, 3].min() > 0.07


def test_causal_predict_batch_and_axis_symmetry():
    h = history()
    action = np.random.default_rng(127).uniform(-0.62, 0.62, (3, 30, 2))
    context = e.condition(h)
    predicted = context.predict(action)
    flipped = e.condition(h.mirrored()).predict(action[:, :, ::-1])
    np.testing.assert_allclose(predicted.path, flipped.path * [1, -1, -1], atol=1e-10)
    np.testing.assert_allclose(predicted.mean, flipped.mean[:, :, ::-1], atol=1e-10)
    short = context.predict(action[:, :7])
    np.testing.assert_allclose(predicted.path[:, :7], short.path, atol=1e-10)
    changed = action.copy()
    changed[:, 7:] = 0.0
    np.testing.assert_array_equal(
        predicted.path[:, :7], context.predict(changed).path[:, :7]
    )
    one = e.condition(h.take(slice(0, 1)))
    got = one.predict(action)
    np.testing.assert_allclose(got.path[0], predicted.path[0], atol=1e-10)
    for i in range(3):
        np.testing.assert_allclose(
            got.path[i], one.predict(action[i : i + 1]).path[0], atol=1e-10
        )
    for bad in (action[:2], action[:, :0], action * np.nan, action + 4):
        with pytest.raises(ValueError):
            context.predict(bad)


def test_zero_requests_from_rest_remain_at_rest():
    x = np.zeros((2, 20, 2))
    h = History(x, np.zeros((2, 20, 6)), np.zeros((2, 20)))
    forecast = e.condition(h).predict(x)
    assert not forecast.path.any() and not forecast.end.any()
