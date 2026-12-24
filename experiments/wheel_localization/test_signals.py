import numpy as np
import pytest

from . import features as F, signals as S, model as M


def fake(batch=7, count=22):
    x = np.random.default_rng(84).normal(size=(batch, count, 9)).astype(np.float32)
    x[..., :2] = np.tanh(x[..., :2])
    return x


def model(name="mixed"):
    rng = np.random.default_rng(242)
    return M.Model(
        name,
        {
            k: rng.normal(size=s).astype(np.float32) * 0.1
            for k, s in M.schema(name).items()
        },
    )


def test_measurement_and_offsets():
    rates = np.zeros((2, 251, 6))
    gyro = np.zeros((2, 251))

    def sensors(fault="clean"):
        return S.measured(rates, gyro, np.random.default_rng(82), fault=fault)

    base = sensors()
    np.testing.assert_array_equal(base, sensors())
    assert np.max(np.std(sensors("skip_zero") - base, axis=1)) < 1e-15
    np.testing.assert_allclose((sensors("yaw_drift") - base)[:, :, 6], 0.015)
    np.testing.assert_array_equal(
        sensors("gyro_delay")[:, :, 6][:, 3:], base[:, :, 6][:, :-3]
    )
    np.testing.assert_array_equal(sensors("flipped")[:, :, :5], base[:, :, :5])
    with pytest.raises(ValueError):
        sensors("unexpected")


def test_exact_block_endpoints_and_boundaries():
    x = np.arange(11, dtype=float)[None, :, None] * np.ones((1, 1, 7))
    u = np.zeros((1, 10, 2))
    u[:, 5:] = 1
    tape = S.reduce(u, x)
    np.testing.assert_array_equal(tape[0, :, :2], [[0.0, 0.0], [1.0, 1.0]])
    np.testing.assert_array_equal(tape[0, :, 2:], np.array([[2.5] * 7, [7.5] * 7]))
    x[:, 5, :] += 10.0
    np.testing.assert_array_equal(
        S.reduce(u, x)[0, :, 2:], np.array([[3.5] * 7, [8.5] * 7])
    )
    with pytest.raises(ValueError):
        S.reduce(u[:, :9], x)
    with pytest.raises(ValueError):
        S.reduce(u, x[:, 1:])
    x[:, 0] = np.nan
    with pytest.raises(ValueError):
        S.reduce(u, x)


@pytest.mark.parametrize("mode", S.MODES)
def test_hidden_wheels_absent_and_reflection(mode):
    raw = fake()
    x = S.Evidence.select(raw, mode)
    hidden = set(range(6)) - set(S.VISIBLE[mode])
    for i in hidden:
        raw[..., 2 + i] = np.nan
    novel = S.Evidence.select(raw, mode)
    a = F.prepare(x)
    b = F.prepare(novel)
    np.testing.assert_array_equal(a.original, b.original)
    np.testing.assert_array_equal(a.reflected, b.reflected)
    np.testing.assert_array_equal(x.mirrored().mirrored().wheels, x.wheels)
    assert x.wheels.shape[-1] == len(S.VISIBLE[mode])
    if mode != "none":
        raw[0, 0, 2 + S.VISIBLE[mode][0]] = np.nan
        with pytest.raises(ValueError):
            S.Evidence.select(raw, mode)
    assert a.original.shape == (*x.omega.shape, F.WIDTH)


@pytest.mark.parametrize("name", M.KINDS)
def test_past_only_dynamics_and_equivariance(name):
    m = model(name)
    for mode in S.MODES:
        x = S.Evidence.select(fake(), mode)
        y = m(x)
        z = m(x.mirrored())
        np.testing.assert_allclose(y.velocity, z.velocity * [1.0, -1.0], atol=2e-6)
        if name != "ridge":
            np.testing.assert_array_equal(y.spread, z.spread)
            assert (y.spread > 0).all()
        for n in [1, 3, 8, 9, 16, 21]:
            past = m(x.until(n))
            np.testing.assert_allclose(
                past.velocity, y.velocity[:, :n], rtol=1e-5, atol=2e-6
            )
            if name != "ridge":
                np.testing.assert_allclose(past.spread, y.spread[:, :n], atol=1e-6)


def test_gyro_changes_pose_and_mirrors_without_translation():
    raw = np.zeros((3, 20, 9), dtype=np.float32)
    raw[..., 8] = 1
    raw[..., 2:5] = -0.5 * S.TRACK / S.RADIUS
    raw[..., 5:8] = 0.5 * S.TRACK / S.RADIUS
    for mode in S.MODES:
        x = S.Evidence.select(raw, mode)
        for median in [False, True]:
            path = S.integrate(S.baseline(x, median=median), x.omega)
            np.testing.assert_allclose(path[:, :, :2], 0.0, atol=1.0e-7)
            np.testing.assert_allclose(path[:, -1, 2], 2.0, atol=1.0e-7)


def test_travel_integration_roundtrip_and_median_with_a_bad_channel():
    x = S.Evidence.select(fake(), "six")
    y = S.baseline(x)
    np.testing.assert_allclose(S.velocity(S.integrate(y, x.omega)), y, atol=1.0e-7)
    raw = np.zeros((1, 23, 9), dtype=np.float32)
    raw[..., 2:8] = 3.0
    raw[..., 7] = -6.0
    x = S.Evidence.select(raw, "six")
    np.testing.assert_allclose(S.baseline(x, median=True)[..., 0], 0.42)
    assert np.max(S.baseline(x)[..., 0]) < 0.3


def test_command_filter_step_and_support():
    u = np.ones((1, 40, 2), dtype=float)
    y = S.nominal(u)
    assert 0.0 < y[0, 0, 0] < 0.35
    assert y[0, -1, 0] == pytest.approx(1, abs=1.0e-6)
    assert np.diff(y[0, :, 0]).min() >= -1.0e-6
    m = model()
    x = S.Evidence.select(fake(2, 85), "none")
    whole = m(x).velocity[:, -1]
    tail = S.Evidence(
        "none",
        x.u[:, -F.HISTORY :],
        x.wheels[:, -F.HISTORY :],
        x.omega[:, -F.HISTORY :],
    )
    np.testing.assert_allclose(m(tail).velocity[:, -1], whole, atol=5.0e-6)


def test_phantom_channels_and_invalid_weights():
    raw = fake()
    with pytest.raises(ValueError):
        S.Evidence.select(raw, "two")
    with pytest.raises(ValueError):
        S.Evidence("none", raw[:, :, :2], raw[:, :, 2:8], raw[:, :, 8])
    with pytest.raises(ValueError):
        M.Model("mixed", {})
    weights = model().weights
    weights["embed.bias"][0] = np.inf
    with pytest.raises(ValueError):
        M.Model("mixed", weights)
