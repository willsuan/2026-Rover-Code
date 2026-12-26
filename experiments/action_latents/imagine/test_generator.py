"""Check ray direction, sensor boundaries, sibling symmetry and exact replay."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from terrain_forecast import sensor
from .. import capture, observe, corpus
from . import field, learn, views, projection

torch.set_num_threads(1)


def ideal(n):
    r = sensor.RIG
    signal = -sensor.rays() @ r.rotation()[2] / r.height_m
    disp = (signal * sensor.SCALE).clip(0, 60000).round().astype(np.uint16)
    return np.stack([disp] * n)


def observations(n=3):
    rng = np.random.default_rng(238)
    raw = {
        k: np.zeros((n, *shape), dtype=dtype)
        for k, (dtype, shape) in capture.OBS.items()
    }
    raw["video"][:] = rng.integers(30, 250, size=raw["video"].shape, dtype=np.uint8)
    raw["disparity"][:] = ideal(n)
    raw["plans"][:] = rng.uniform(0.1, 0.8, size=raw["plans"].shape)
    paths = np.stack([observe.rigid(row)[0] for row in raw["plans"]])
    d = dict(
        camera=np.stack([observe.images(v) for v in raw["video"]]),
        history=np.zeros((n, 20, 9), "f"),
        terrain=np.zeros((n, 3, 12, 13), "f"),
        plans=raw["plans"].copy(),
        paired=paths,
        rigid=paths,
        tilt_prior=np.zeros((n, 7, 20), "f"),
        slip_prior=np.zeros((n, 7, 20), "f"),
    )
    return d, raw


def sample(n=3):
    return views.inputs(*observations(n), controls=True)


def test_plane_axis_and_fallback():
    disparity = ideal(3)
    disparity[1, 30:39, 40:60] = 6000
    disparity[2] = 0
    surface = projection.plane(disparity)
    assert surface.measured.tolist() == [True, True, False]
    np.testing.assert_allclose(surface.height, sensor.RIG.height_m, atol=0.002)
    np.testing.assert_allclose(
        surface.rotation, np.tile(sensor.RIG.rotation(), (3, 1, 1)), atol=0.001
    )
    with pytest.raises(ValueError):
        projection.plane(disparity.astype("f"))


def test_stationary_grid_and_steering():
    path = np.zeros((1, 7, 4, 3), "f")
    path[0, 1, :, 2] = 0.12
    path[0, 2, :, 0] = 0.3
    u, v, mask = projection.coordinates(projection.plane(ideal(1)), path)
    j = 12 + 24 * 10
    assert mask[0, :3, :, j].all()
    assert u[0, 0, 0, j] == pytest.approx(12 * 4 + 1.5)
    assert v[0, 0, 0, j] == pytest.approx(10 * 4 + 1.5)
    assert u[0, 1, 0, j] < u[0, 0, 0, j]
    assert v[0, 2, 0, j] < v[0, 0, 0, j]
    path[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        projection.coordinates(projection.plane(ideal(1)), path)


def test_missing_pixels_are_never_correspondences():
    s = projection.plane(ideal(1))
    image = np.zeros((1, 60, 96, 3), np.uint8)
    image[:, :, 10:21] = 86
    out, valid = projection.forecast(image, s, np.zeros((1, 7, 4, 3)))
    np.testing.assert_allclose(out, 86)
    assert valid.any() and not valid[..., 10].any()
    out, valid = projection.forecast(image * 0, s, np.zeros((1, 7, 4, 3)))
    assert not valid.any() and not out.any()


def test_target_rejected_and_wrong_observations_fail():
    d, r = observations()
    with pytest.raises(ValueError):
        views.inputs(d, dict(r, future=r["video"]), controls=True)
    with pytest.raises(ValueError):
        views.inputs(dict(d, path=d["paired"]), r, controls=True)
    with pytest.raises(ValueError):
        views.inputs(dict(d, plans=d["plans"][:, ::-1]), r, controls=True)
    r["video"][:] = 7
    with pytest.raises(ValueError):
        views.inputs(d, r, controls=False)


def test_pack_order_and_whitening():
    x = torch.randn(2, 7, 4, 15, 24, 3)
    y = views.tiles(x)
    np.testing.assert_array_equal(y[1, 2, 9], x[1, 2, :, 3:6, 3:6].reshape(-1))
    assert torch.equal(views.raster(y), x)
    w = field.Transform().estimate([y])
    torch.testing.assert_close(w.unpack(w.pack(y)), y, atol=3.0e-6, rtol=2.0e-6)
    with pytest.raises(ValueError):
        w.estimate([y[0, 1]])
    with pytest.raises(ValueError):
        views.tiles(x[:, :, :2])
    with pytest.raises(ValueError):
        views.raster(y[..., :1])


def test_straight_velocity_zero_start_and_siblings():
    d = sample(2)
    shift = torch.randperm(7)
    moved = {
        k: v[:, shift] if k in ("warp", "seen", "actions", "rigid") else v
        for k, v in d.items()
    }
    for name in views.METHODS:
        torch.testing.assert_close(
            views.baseline(d, name)[:, shift], views.baseline(moved, name)
        )
    f = field.Flow()
    mu = field.Mean()
    torch.testing.assert_close(mu(d)[:, shift], mu(moved))
    z = torch.randn(3, 2, 1, 40, 108)
    straight = f.draw(f.context(d), z, 3)
    torch.testing.assert_close(straight, z.expand_as(straight))
    for count in (True, 0, -1):
        with pytest.raises(ValueError):
            f.draw(f.context(d), z, count)
    f.velocity[-1].reset_parameters()
    torch.testing.assert_close(
        f.draw(f.context(d), z, 3)[:, :, shift], f.draw(f.context(moved), z, 3)
    )
    t = torch.tensor(0.5)
    target = z * 3
    _, v = field.straight(z, target, t)
    torch.testing.assert_close(v, 2 * z)


def test_two_pass_cpu_training_and_roundtrip():
    d = sample(2)
    y = views.baseline(d, "last").byte()
    fit = views.Views(d, y, {}, "fit", "clean")
    dev = replace(fit, part="dev")

    def run():
        learn.setup()
        m = learn.System()
        for role in ("mean", "flow"):
            if role == "flow":
                learn.condition(m, fit)
            learn.train(m, fit, dev, role, 1)
        return m.encode()

    a = run()
    assert a == run() == learn.System.decode(a).encode()
    with pytest.raises(ValueError):
        learn.train(learn.System(), dev, fit, "mean", 1)
    with pytest.raises(ValueError):
        learn.System.decode(corpus.encode({"p": np.zeros(3)}))
