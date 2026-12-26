"""Small deterministic checks for same-mask retrospective geometry."""

from types import SimpleNamespace

import numpy as np
import pytest

from ... import boulders
from .. import scan
from . import CANDIDATES, METHODS, TRAIN, DEV, TEST, compare, fit, model, rays, queries


def fixture():
    # The far layer has far stronger single-frame confidence.
    d = np.full((16, 16), 54, np.float32)
    d[0, 0] = 0
    raster = scan.Projection(np.where(d > 0, 0, -1), d)
    z = np.array([[8, 9, 10, 50, 50.1, 50.3], [9, 9, 0, 0, 0, 0]], np.float32)
    w = np.array([[10, 10, 10, 1, 1, 1], [1, 1, 0, 0, 0, 0]], np.float32)
    evidence = rays.Evidence(np.array([20, 21]), z, w, np.where(z > 0, 0, -1))
    sites = rays.propose(raster, evidence)
    estimates = {k: sites.data[:, j] for j, k in enumerate(CANDIDATES)}
    for k in ("global", "learned"):
        estimates[k] = estimates["front"].copy()
    return compare.Forecast(raster, evidence, sites, estimates, {})


def test_front_layer_and_fixed_support():
    forecast = fixture()
    assert forecast.sites.indices.tolist() == [20]
    assert forecast.sites.data.shape == (1, model.D)
    assert forecast.estimates["weighted"][0] == 9
    assert forecast.estimates["median"][0] == 10
    assert forecast.estimates["guarded"][0] == forecast.estimates["front"][0] >= 50
    before = forecast.coarse.disparity.copy()
    for method in METHODS:
        result = forecast.image(method)
        np.testing.assert_array_equal(result > 0, forecast.coarse.support)
        assert result.ravel()[21] == 54
    np.testing.assert_array_equal(before, forecast.coarse.disparity)
    forecast.estimates["learned"][0] = 0
    with pytest.raises(ValueError, match="support"):
        forecast.image("learned")


def test_sparse_and_unweighted():
    forecast = fixture()
    ev = forecast.evidence
    ev.weights[:] = 0
    sites = rays.propose(forecast.coarse, ev)
    for name in ("weighted", "front", "guarded"):
        assert sites.data[0, CANDIDATES.index(name)] == 54
    ev.values[:] = 0
    assert rays.propose(forecast.coarse, ev).data.shape == (0, model.D)
    with pytest.raises(ValueError, match="three"):
        rays.candidates(ev.values, ev.weights, np.ones(2))


def test_measure_has_no_effect_on_predictions():
    result = fixture()
    before = result.image("learned")
    truth = result.coarse.disparity.copy()
    truth.ravel()[20] = 50
    row = compare.measure(result, truth)
    assert row["hits"] == 255 and row["eligible"] == 1
    close = row["regions"]["near"]
    assert close["supported"] == 255
    assert close["estimates"]["coarse"]["failure"] == 1
    assert close["estimates"]["front"]["failure"] == 0
    truth[:] = 0
    sky = compare.measure(result, truth)
    assert sky["sky"] == row["hits"]
    assert compare.summarize([row, sky])["regions"]["near"]["supported"] == 255
    np.testing.assert_array_equal(before, result.image("learned"))
    truth[0, 0] = float("nan")
    with pytest.raises(ValueError, match="invalid"):
        compare.measure(result, truth)


def test_decision_requires_every_site_and_comparison():
    with pytest.raises(ValueError, match="incomplete"):
        compare.decide({})
    failed = compare.decide({k: compare.summarize([]) for k in TEST})
    assert not failed["prefer_learned"] and not failed["prefer_front"]
    result = fixture()
    truth = result.image("front")
    summary = compare.summarize([compare.measure(result, truth)])
    values = {k: summary for k in TEST}
    tie = compare.decide(values)
    assert not tie["prefer_learned"] and tie["prefer_front"]
    assert tie["wins"] == {"coarse": len(TEST), "front": 0}


def test_query_placement_and_separation():
    rng = np.random.default_rng(11)
    rocks = [
        boulders.rock(rng, x, 0, z, 1, 1, 1, False, 0)
        for x, z in [(3, 7), (-3, 5), (3, 12)]
    ]
    field = SimpleNamespace(rocks=rocks, elevation=lambda x, z: np.zeros_like(x))
    views = queries.requested(field, np.eye(4))
    assert [q.offset for q in views] == [1.15, 1.5, 1.85]
    for item in views:
        np.testing.assert_allclose(
            item.pose @ item.camera_from_map, np.eye(4), atol=1e-6
        )
        assert item.pose[1, 3] <= -0.25
    field.rocks = rocks[:2]
    with pytest.raises(ValueError, match="missing"):
        queries.requested(field, np.eye(4))
    assert len(set(TRAIN + DEV + TEST)) == len(TRAIN + DEV + TEST)
    with pytest.raises(ValueError, match="unexpected"):
        fit.examples(TEST[0])
    with pytest.raises(ValueError, match="unexpected"):
        compare.evaluate(DEV[0], {})


@pytest.mark.parametrize("kind", ["global", "learned"])
def test_mixture_export_and_guardrails(monkeypatch, kind):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    monkeypatch.setattr(model, "EPOCHS", 2)
    rng = np.random.default_rng(122)
    x = rng.uniform(5, 15, size=(72, model.D)).astype(np.float32)
    y = x[:, 1].copy()
    net, history = model.fit(kind, (x[:60], y[:60]), (x[60:], y[60:]))
    assert len(history) == 2 and np.isfinite(history).all()
    reload = model.Model(
        kind, {k: np.asarray(v, np.float32) for k, v in net.export().items()}
    )
    np.testing.assert_array_equal(reload.predict(x), net.predict(x))
    assert reload.predict(x[:0]).shape == (0,)
    x[0, 0] = 0
    with pytest.raises(ValueError, match="proposals"):
        net.predict(x)
    with pytest.raises(ValueError, match="parameters"):
        model.Model(kind, {})


def test_rgb_uses_single_prior_frame_and_preserves_unsupported():
    from .illustrate import source_colors, fixed

    result = fixture()
    colors = [np.array([[j, 0, 255 - j]], np.uint8) for j in range(6)]
    rgb = np.full((16, 16, 3), 77, np.uint8)
    selected = source_colors(colors, result, rgb)
    assert selected.reshape(-1, 3)[20].tolist() == [4, 0, 251]
    assert np.sum(selected != rgb) == 3
    assert fixed(np.array([0, 1, 1.5, 300])).tolist() == [0, 256, 384, 65535]
    result.evidence.samples[0, :] = -1
    with pytest.raises(ValueError, match="no source"):
        source_colors(colors, result, rgb)
