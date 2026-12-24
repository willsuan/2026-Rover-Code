from __future__ import annotations
from types import SimpleNamespace

import numpy as np
import pytest

from . import conditions, evaluate, metrics, predict, render, samples
from .test_geometry import recording


def test_splat_respects_occlusion_order_and_holes():
    p = np.array([[1.0, 1.0], [1.0, 1.0], [2.5, 2.5], [2.5, 2.5]], np.float32)
    d = np.array([20.0, 28.0, 10.0, 10.5], np.float32)
    gray = np.array([90.0, 30.0, 10.0, 16.0], np.float32)
    for k in (np.arange(len(d)), np.arange(len(d))[::-1]):
        a = render.splat((4, 5), render.Landing(p[k], d[k]), gray[k])
        assert a.seen.sum() == 5
        assert a.gray[1, 1] == 30
        np.testing.assert_array_equal(a.gray[2:4, 2:4], 13)
        assert np.isnan(a.gray[~a.seen]).all()
    with pytest.raises(ValueError):
        render.splat((3, 4), render.Landing(p, d), gray)
    with pytest.raises(ValueError):
        render.splat((4, 5), render.Landing(p, -d), gray)


def test_raster_respects_empty_and_invalid_observations():
    landing = render.Landing(np.empty((0, 2), np.float32), np.empty(0, np.float32))
    im = render.splat((12, 10), landing, np.empty(0, np.float32))
    assert np.isnan(im.gray).all() and not im.seen.any()
    assert metrics.image_errors({"stereo": im}, None, None) == (0, None)


def test_fixed_pixels_are_common_and_rejected_pixels_still_hurt():
    a = np.zeros((10, 10), np.float32)
    b = a.copy()
    b[0, :] = np.nan
    guesses = {k: render.Image(a, np.ones_like(a)) for k in metrics.ARMS}
    guesses["full"] = render.Image(b, np.isfinite(b).astype(float))
    prev = np.full(a.shape, 204, np.uint8)
    now = np.zeros(a.shape, np.uint8)
    count, e = metrics.image_errors(guesses, prev, now)
    assert count == 90 and np.all(e[:, 0] == 0)
    assert e[metrics.ARMS.index("full"), -1] == pytest.approx(20.4)
    assert e[metrics.ARMS.index("stereo"), -1] == 0


def test_rotation_raster_compares_same_optical_pixels():
    f = recording()
    s = samples.surface(f)
    z, q = render.projectable(s, np.eye(4))
    guesses = render.estimates(z, q, {})
    a = metrics.canvases(z, q, np.eye(4), guesses, f.left)
    np.testing.assert_allclose(a["rotation"].gray, f.left, atol=0.005)
    subset = a["stereo"].seen
    assert subset.sum() > 10000
    np.testing.assert_allclose(a["stereo"].gray[subset], f.left[subset], atol=0.007)


def test_causal_experiment_includes_unpredicted_motion_loss():
    f = recording()

    def good():
        return dict(reason=None, query_from_source=np.eye(4).tolist())

    rows = [
        good(),
        dict(reason="no_consensus", query_from_source=None),
        good(),
        dict(reason="capture_gap", query_from_source=None),
        good(),
        good(),
    ]
    for j, r in enumerate(rows):
        r["index"] = j
    stream = ((j, f, p, m, f) for j, (p, m) in enumerate(conditions.queries(rows)))
    nets = {
        k: SimpleNamespace(predict=lambda x: predict.conventional(x, 0))
        for k in predict.KINDS
    }
    records = evaluate.experiment(stream, rows, nets)
    report = evaluate.summarize(records, rows, f.camera.shape)
    assert report["prior"]["eligible"] == 2 and report["prior"]["dense"] == 0
    assert (
        report["conditional"]["eligible"] == 4 and report["conditional"]["dense"] == 2
    )
    assert report["prior"]["images"] is None
    assert np.array_equal(
        records["prior"]["eligible"], [False, True, False, False, False, True]
    )
    for spec in report.values():
        assert spec["rays"]["methods"]["stereo"]["mae"] < 0.001
    records["prior"]["eligible"][1] = False
    with pytest.raises(ValueError):
        evaluate.summarize(records, rows, f.camera.shape)


def test_block_interval_preserves_pairs_and_unequal_counts():
    a = np.arange(50)
    b = a + 2
    report = metrics.paired_interval(a, b, a // 17)
    assert report == dict(mean=-2.0, interval95=[-2.0, -2.0], blocks=3)
    with pytest.raises(ValueError):
        metrics.paired_interval(a, b[1:], a // 17)
