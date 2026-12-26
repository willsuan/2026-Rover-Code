"""Small numerical probes of search direction, weak labels and immutable geometry."""

from dataclasses import replace

import numpy as np
import pytest

from stereo_quality.data import Images
from .. import memory, quality
from ..completion import compare as earlier, mixture
from ..cpu.predict import Reference
from ..test_filter import models
from ..test_geometry import CAMERA, plane
from . import METHODS, RANKINGS, compare, inference, match, model


def test_reciprocal_finds_known_plane_and_rejects_empty_or_ambiguous_patches():
    pair = plane()
    sites = match.reciprocal(pair)
    assert sites.corners >= len(sites.indices) >= int(sites.strict.sum()) > 20
    assert len(np.unique(sites.indices)) == len(sites.indices)
    np.testing.assert_allclose(sites.disparity, 12, atol=0.20)
    blank = Images(CAMERA, pair.left, np.zeros_like(pair.right))
    assert not len(match.reciprocal(blank).indices)
    repeated = np.tile(pair.left[:11, :11], (1, 4))
    assert match.peak(repeated[:, :11], repeated) is None
    assert match.peak(pair.left[:11, :11], pair.left[:11, :33]) is None
    with pytest.raises(ValueError, match="aligned"):
        match.reciprocal(replace(pair, camera=replace(CAMERA, offset_px=0.25)))


def test_matching_respects_order_and_bounds():
    labels = match.Sites(
        np.array([59, 4, 15, 1, 81]),
        np.ones(5, np.float32),
        np.zeros(5, bool),
        7,
    )
    i, j = inference.intersect(np.array([4, 7, 15, 59]), labels)
    np.testing.assert_array_equal(i, [3, 0, 2])
    np.testing.assert_array_equal(j, [0, 1, 2])
    i, j = inference.intersect(np.array([], dtype=int), labels)
    assert len(i) == len(j) == 0


def test_bounded_corrections_and_target_isolation():
    first, second = plane(), plane(2)
    history = memory.update(first, None)
    engine = Reference(models()["temporal"])
    frame = engine.predict(history, second.left)
    samples = inference.common(engine, history, second.left, frame.step)
    assert len(samples.indices) > 1000
    assert np.all(frame.scale.ravel()[samples.indices] > 0)
    d = samples.data[:, quality.D]
    controls = model.fit(samples.data, d + np.float32(1.0))
    for value in controls.predict(samples.data).values():
        np.testing.assert_allclose(value, d + np.float32(0.75), atol=0.001)
    weights = {k: np.zeros(s, np.float32) for k, s in quality.SHAPES.items()}
    weights["spread"].fill(1)
    geometry = quality.Model(weights)
    package = dict(controls=controls, procedural=geometry, patch=geometry)
    changed = replace(second, right=np.zeros_like(second.right))
    one = inference.forecast(engine, package, history, second.left)
    two = inference.forecast(engine, package, history, changed.left)
    for method in METHODS:
        np.testing.assert_array_equal(one.disparities[method], two.disparities[method])
    np.testing.assert_array_equal(one.disparities["patch"], d)
    np.testing.assert_array_equal(one.frame.image, frame.image)
    np.testing.assert_array_equal(
        one.frame.step.right_prior.d, frame.step.right_prior.d
    )
    dummy = mixture.Model("global", dict(logits=np.zeros(mixture.OUTPUTS, np.float32)))
    base = dict.fromkeys(("adaptive", "global"), dummy)
    stream = [(0, 0, first), (1, 10, second)]
    expected, _ = earlier.replay(stream, [(0, 1)], engine, base)
    rows, times = compare.replay(stream, expected, engine, package)
    summary = compare.summarize(rows)
    assert summary["accepted"] == len(times) == 1
    assert summary["subsets"]["main"]["samples"] >= 10
    assert not summary["decision"]["prefer_correction"]
    with pytest.raises(ValueError, match="base"):
        compare.replay([(0, 0, first), (1, 10, changed)], expected, engine, package)


def test_ranking_uses_uncorrected_fused_label_and_reports_false_confidence():
    truth = np.full(10, 12, np.float32)
    old = truth.copy()
    old[:3] = [13.25, 9.0, 20.0]
    values = dict.fromkeys(METHODS, old)
    values["patch"] = truth
    rankings = dict.fromkeys(RANKINGS, np.ones_like(truth))
    rankings["patch"] = np.array([0.1, 0.2, 0.1] + [0.95] * 7, np.float32)
    output = inference.Output(None, np.arange(10), values, rankings, {})
    result = compare.score(output, output.indices, truth)
    assert result["comparison"]["patch"]["mae"] == 0
    assert result["comparison"]["fused"]["above_one"] == pytest.approx(0.3)
    assert result["bad"] == pytest.approx(0.3)
    assert result["ranked"]["patch"] == 0
    assert result["calibration"]["patch"]["accepted"] == 7
    assert result["calibration"]["procedural"]["wrong"] == 3
    rows = [
        dict(
            index=i,
            block=i,
            status="ok",
            common=10,
            labels=10,
            strong=10,
            corners=10,
            main=result,
            strict=result,
        )
        for i in range(11)
    ]
    summary = compare.summarize(rows)
    assert all(summary["decision"].values())
    assert compare.score(output, np.array([], int), truth[:0]) == {"count": 0}
