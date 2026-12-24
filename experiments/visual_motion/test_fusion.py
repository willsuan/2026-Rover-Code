from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest

from wheel_localization import signals as S, model as W
from rover_replay import local_motion as L

from . import evidence as E, fusion as F, evaluate as D, cohort as T


def local():
    _, p = L._reader()
    return W.Model(
        "mixed",
        {(k if k.endswith(".bias") else k + ".weight"): v.T for k, v in p.items()},
    )


def panel(seed=7):
    rng = np.random.default_rng(seed)
    n = 3
    length = 50
    raw = rng.uniform(-0.5, 0.5, (n, length, 9)).astype("f4")
    images = np.zeros((n, length, 4, 14), "f4")
    quality = np.zeros((n, length, 8), "f4")
    quality[..., 6] = 61
    images[..., :] = [
        1.0,
        0.5,
        0.02,
        0,
        54,
        53,
        50,
        8,
        0.17,
        0.5,
        0.002,
        1.0,
        2.4,
        0.12,
    ]
    images[..., 1:3] += rng.normal(size=images[..., 1:3].shape) * 0.015
    images[:, 6:12] = 0
    images[:, 3, 1] = 0
    images[:, 4, 2:] = 0
    truth = np.zeros((n, length, 3), "f4")
    truth[:, :, 0] = np.arange(1, 51) * 0.03
    return T.Panel(
        [{"physics": str(i)} for i in range(n)],
        dict(raw=raw, images=images, quality=quality),
        truth,
        {},
    )


def make(kind):
    rng = np.random.default_rng(8412)
    return F.Model(
        kind,
        {
            k: rng.normal(0.0, 0.06, shape).astype("f4")
            for k, shape in F.schema(kind).items()
        },
    )


@pytest.mark.parametrize("mode", E.MODES)
@pytest.mark.parametrize("method", F.NETWORKS)
def test_current_and_past_only(mode, method):
    v = panel().view(mode)
    net = local()
    b = E.encode(v, net)
    model = make(method)
    y = model(b)
    np.testing.assert_allclose(y.weights.sum(axis=2), 1.0, atol=3.0e-7)
    assert not y.weights[~b.valid].any()
    assert np.array_equal(y.velocity[:, 6:12], b.local[:, 6:12])
    assert np.array_equal(y.scale[:, 6:12], b.spread[:, 6:12])
    correction = y.velocity - (y.weights * b.choices).sum(axis=-2)
    assert np.max(abs(correction)) <= (
        F.MAX_CORRECTION + 1.0e-6 if method == "corrected" else 1.0e-7
    )
    for end in (1, 2, 4, 5, 11, 13, 31, 37, 49):
        prior = model(E.encode(v.until(end), net))
        np.testing.assert_allclose(y.velocity[:, :end], prior.velocity, atol=1.0e-6)
        np.testing.assert_allclose(y.scale[:, :end], prior.scale, atol=1.0e-6)


def test_gyro_only_cannot_see_wheels_or_pose_labels():
    sample = panel()
    before = E.encode(sample.view("none"), local())
    sample.measurements["raw"][..., 2:-1] = np.nan
    sample.truth[:] = np.nan
    after = E.encode(sample.view("none"), local())
    np.testing.assert_array_equal(before.features, after.features)
    np.testing.assert_array_equal(before.choices, after.choices)
    with pytest.raises(ValueError):
        sample.view("six")


def test_complete_camera_loss_uses_local_for_every_method():
    sample = panel()
    sample.measurements["images"][:] = 0.0
    sample.measurements["quality"][:] = 0.0
    v = sample.view("none")
    b = E.encode(v, local())
    for k in F.BASELINES:
        if k != "nominal":
            assert np.array_equal(F.geometry(k, b, v).velocity, b.local)
    c = F.Model("constant", {m: F.constant_fit(b, sample.truth) for m in E.MODES})
    for net in (c, *map(make, F.NETWORKS)):
        assert np.array_equal(net(b).velocity, b.local)


@pytest.mark.parametrize(
    "col,bad",
    [(0, 0.3), (0, 0.0), (1, 1.6), (4, 95), (5, 1), (6, 60), (8, -0.1), (9, np.nan)],
)
def test_unusable_track_summary(col, bad):
    p = panel()
    p.measurements["images"][1, 2, 3, col] = bad
    with pytest.raises(ValueError):
        p.view("none")


def test_constant_control_exact_fit():
    p = panel()
    v = p.view("none")
    b = E.encode(v, local())
    d = F.hard(b, 4).velocity
    target = S.integrate(0.6 * b.local + 0.4 * d, b.omega)
    assert F.constant_fit(b, target)[0] == pytest.approx(0.4)


def test_uncertainty_and_paired_resampling():
    values = dict(end_m=np.arange(1, 257) / 1000, scale_m=np.full(256, 0.1))
    q = D.calibrate(values, False)
    assert q["rank"] == 245
    assert q["fixed_m"] == pytest.approx(0.245)
    assert q["factor"] == pytest.approx(2.45)
    assert D.coverage(q, values)["fixed_covered"] == 245
    res = D.paired(np.zeros(256), np.ones(256))
    assert res["reduced"] == 256 and res["interval95"] == [-1, -1]
    with pytest.raises(ValueError):
        D.calibrate(dict(values, scale_m=np.zeros(256)), False)
    with pytest.raises(ValueError):
        T.independent([panel(), panel()])


def test_identity_and_missing_profiles():
    with pytest.raises(ValueError):
        F.Model("constant", {"none": np.array([0.2], np.float32)})
    net = make("corrected")
    key = next(iter(net.weights))
    dims = net.weights[key].shape
    for value in (
        np.full(dims, np.nan, "f4"),
        np.zeros(dims, "f8"),
        np.zeros((4,), "f4"),
    ):
        with pytest.raises(ValueError):
            replace(net, weights={**net.weights, key: value})
    with pytest.raises(ValueError):
        E.encode(panel().view("six"), SimpleNamespace(name="point"))


@pytest.mark.parametrize("kind", F.NETWORKS)
def test_training_reader_agreement(kind):
    torch = pytest.importorskip("torch")
    from . import train

    torch.set_num_threads(1)
    p = panel()
    data = train.prepare(p, local())
    weights = make(kind).weights
    assert train.compare(weights, kind, data, p.truth) < 2e-5
