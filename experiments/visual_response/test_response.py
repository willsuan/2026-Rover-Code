import numpy as np
import pytest

from response_study import kernels
from rover_dynamics.observations import DT
from . import record as R, response as G, window as W, samples as T


def example(n=6):
    g = np.random.default_rng(502)
    past = g.uniform(-0.7, 0.7, (n, 20, 2)).astype("f4")
    v = g.uniform(-0.2, 0.2, (n, 20, 3)).astype("f4")
    plan = g.uniform(-0.7, 0.7, (n, 30, 2)).astype("f4")
    return W.History(past, v), plan


def test_previous_average_is_the_correct_boundary():
    g = G.bank()
    rng = np.random.default_rng(93)
    commands = rng.normal(size=(len(g.delay), 32))
    v0 = rng.normal(size=len(commands))
    _, mean = kernels.filters(g.delay, g.tau)
    true = (mean.control @ commands[..., None])[..., 0] + mean.initial * v0[:, None]
    estimated = (g.drive[:, :29, :32] @ commands[..., None])[..., 0] + g.carry[
        :, :29
    ] * true[:, :1]
    np.testing.assert_allclose(estimated, true[:, 1:], rtol=0, atol=2.0e-12)
    assert g.taps.min() >= 0
    np.testing.assert_allclose(
        g.carry + g.drive.sum(axis=-1), 1.0, atol=1e-12, rtol=0.0
    )


def test_correct_delay_and_time_constant_reduce_error():
    rng = np.random.default_rng(24)
    a = rng.uniform(-0.85, 0.85, (12, 50, 2))
    h = G.kernels(np.array([0.16]), np.array([0.29]))
    impulse = np.zeros((12, 53, 2))
    impulse[:, 3:] = a
    y = np.zeros_like(a)
    for k in range(50):
        y[:, k] = h.decay[0] * y[:, k - 1] + G.GAIN * (
            h.taps[0, ::-1] @ impulse[:, k : k + 4]
        )
    observed = np.stack(
        (
            y.mean(-1),
            np.zeros(y.shape[:2]),
            np.diff(y, axis=-1)[..., 0] / (2 * G.HALF_WIDTH),
        ),
        axis=-1,
    )
    history = W.History(a[:, :20], observed[:, :20])

    def error(fixed):
        return np.abs(
            G.condition(history, fixed=fixed).means(a[:, 20:]) - y[:, 20:]
        ).mean()

    assert error(False) < error(True) / 4


@pytest.mark.parametrize("fixed", [True, False])
def test_prefix_reflection_and_one_to_many(fixed):
    h, u = example()
    model = G.condition(h, fixed=fixed)
    expected = model.predict(u).path
    flip = G.condition(h.reflect(), fixed=fixed).predict(u[..., ::-1]).path
    np.testing.assert_allclose(flip, expected * [1, -1, -1], atol=1.0e-10)
    for length in (1, 2, 8, 20, 26, 29):
        truncated = model.predict(u[:, :length]).path
        np.testing.assert_allclose(truncated, expected[:, :length], atol=1.0e-12)
    same = G.condition(h.take(slice(1)), fixed=fixed).predict(u)
    for i in range(len(u)):
        np.testing.assert_allclose(
            G.condition(h.take(slice(1)), fixed=fixed).predict(u[i : i + 1]).path[0],
            same.path[i],
            atol=1.0e-10,
        )
    for plan in (u[:2], u[:, :0], u * 10, np.full_like(u, np.nan)):
        with pytest.raises(ValueError):
            model.predict(plan)


def test_stationary_invariance_and_routing():
    h, u = example()
    z = W.History(h.actions * 0, h.motion * 0)
    y = G.condition(z)
    assert not y.predict(u * 0).path.any()
    u[:] = 0.5
    v = y.predict(u)
    assert not v.twist[..., 1:].any()
    np.testing.assert_allclose(v.path[..., 0], DT * np.cumsum(v.twist[..., 0], axis=1))
    assert np.all(np.diff(v.twist[..., 0], axis=1) > 0)
    assert np.isfinite(y.stats).all()


def test_appearance_pairing_and_holdout():
    for i in range(32):
        a = [R.appearance(R.Index.make(k, False), i) for k in R.HELD]
        assert all(x == a[0] for x in a)
        _, gaps = a[0]
        if gaps:
            assert len(gaps) == 8 and 20 < min(gaps) and max(gaps) < 40
        assert a[0][0].errors != R.appearance(R.Index.make("dev", False), i)[0].errors
    assert len({R.Index.make(k, False).start for k in R.TRAIN}) == 24


def test_shadow_labels_do_not_reach_predictor():
    h, p = example()
    d = dict(
        request=np.concatenate((h.actions, p), axis=1),
        camera=h.motion[..., :2],
        gyro=h.motion[..., 2],
    )
    hide = np.full((len(p), 20, 7), np.nan)
    v = T.Examples(
        dict(d, path=hide, past=hide, privileged=hide), {}, {}, "toy", "local"
    )
    y = v.history()
    assert np.array_equal(y.actions, h.actions)
    assert np.array_equal(y.motion, h.motion)
    with pytest.raises(ValueError):
        v.history("privileged")


def test_recorder_matches_six_encoder_source():
    key = R.Index.make("lag", True)
    row, x = R.simulate(key, 1)
    T.verify_row(key, row, x)
    a = R.drives.simulate(key.seed, "lag", 1)
    np.testing.assert_array_equal(a["path"], x["path"])
    np.testing.assert_array_equal(a["rate"][:20], x["privileged"][..., :6])
    np.testing.assert_array_equal(a["request"], x["request"][20:])
    batch = {k: v[None] for k, v in x.items()}
    R.check(batch, 1)
    batch["gyro"][0, -1] = np.nan
    with pytest.raises(ValueError):
        R.check(batch, 1)
