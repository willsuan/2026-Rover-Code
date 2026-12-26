"""Behavioral checks for matched quotas and separate depth outcomes."""

from dataclasses import replace

import numpy as np
import pytest

from ... import quarry
from ..consensus import TEST as PREVIOUS
from . import TRAIN, DEV, TEST, METHODS, DEPTHS, TRACE, compare, evidence, fit


def example():
    ids = np.arange(10)
    source = np.array([55] * 6 + [45] * 4, np.float32)
    scores = np.arange(10, dtype=np.float32) / 9
    estimates = {k: source.copy() for k in DEPTHS}
    estimates["corrected"][:2] += 2
    inspection = evidence.Inspection(
        ids, estimates, np.zeros((10, len(TRACE)), np.float32), {}, {}, {}
    )
    f = compare.Forecast(
        inspection,
        {k: scores for k in METHODS},
        {k: compare.budgets(scores) for k in METHODS},
        {},
    )
    truth = f.scene.raster(source)
    truth.ravel()[7] = 40
    truth.ravel()[8] = 0
    unseen = np.zeros_like(truth, bool)
    unseen.ravel()[[3, 7]] = True
    return f, truth, unseen


def test_matched_counts_fixed_before_scoring():
    result, truth, unseen = example()
    row = compare.measure(result, truth, unseen)
    assert row["candidates"] == 10 and row["finite"] == 9 and row["near"] == 6
    assert row["unseen"] == 2
    assert row["depth"]["corrected"]["wrong"] == 4
    assert row["depth"]["robust"]["wrong"] == 2
    summary = compare.summarize([row, row])
    assert summary["depth"]["robust"]["pixels"] == pytest.approx(5 / 9)
    path = summary["rankings"]["path"]
    assert path["p30"]["kept"] == 6 and path["p30"]["failure"] == pytest.approx(2 / 3)
    assert path["p70"]["kept"] == 14 and path["p70"]["close_recall"] == 0.5
    assert path["p30"]["unseen_false_fraction"] == 0.5
    assert path["t95"]["kept"] == 2 and path["t95"]["failure"] == 0
    before = result.masks["path"]["p30"].copy()
    compare.measure(result, truth * 2, unseen)
    np.testing.assert_array_equal(before, result.masks["path"]["p30"])


def test_ties_and_threshold_abstention():
    a = np.full(120, 0.2, np.float32)
    first = compare.budgets(a)
    assert first["p30"].sum() == 36 and first["p70"].sum() == 84
    assert not first["t95"].any()
    np.testing.assert_array_equal(first["p30"], compare.budgets(a)["p30"])
    assert first["p70"][first["p30"]].all()
    for bad in (np.array([]), np.array([np.nan]), np.array([1.1]), np.ones((3, 1))):
        with pytest.raises(ValueError, match="probability"):
            compare.budgets(bad)


def test_foreground_reference_required_and_support_unchanged():
    result, truth, unseen = example()
    unseen.ravel()[8] = True
    with pytest.raises(ValueError, match="labels"):
        compare.measure(result, truth, unseen)
    unseen.ravel()[8] = False
    result.scene.estimates["robust"][0] = 0
    with pytest.raises(ValueError, match="support"):
        compare.measure(result, truth, unseen)


def test_paths_and_endpoint_have_matching_common_features():
    data = np.random.default_rng(4).uniform(size=(12, len(TRACE))).astype(np.float32)
    frame = np.zeros((12, 19), np.float32)
    values, scores = evidence.channels(data, frame)
    assert values["path"].shape == values["endpoint"].shape == (12, 19)
    np.testing.assert_array_equal(values["path"][:, :13], values["endpoint"][:, :13])
    assert np.all((scores >= 0) & (scores <= 1))
    shifted = data.copy()
    shifted[:, -6:] = 0
    other, _ = evidence.channels(shifted, frame)
    np.testing.assert_array_equal(values["endpoint"], other["endpoint"])
    assert not np.array_equal(values["path"], other["path"])


def test_decision_does_not_accept_ties_or_empty_sites():
    result, truth, unseen = example()
    item = compare.summarize([compare.measure(result, truth, unseen)])
    sites = {k: item for k in TEST}
    ties = compare.decide(sites)
    assert not ties["prefer_path"] and not ties["prefer_step"]
    sites[TEST[0]] = compare.summarize([])
    assert not compare.decide(sites)["prefer_path"]
    sites.pop(TEST[-1])
    with pytest.raises(ValueError, match="incomplete"):
        compare.decide(sites)


def test_frozen_splits():
    assert len(set(TRAIN + DEV + TEST + PREVIOUS)) == len(TRAIN + DEV + TEST + PREVIOUS)
    with pytest.raises(ValueError, match="training"):
        fit.examples(TEST[0], None, None)
    with pytest.raises(ValueError, match="evaluation"):
        compare.evaluate(TRAIN[0], None, None, None)
    result, _, _ = example()
    scene = replace(result.scene, indices=result.scene.indices[:3])
    mask = scene.raster(np.array([True, False, True]))
    assert mask.shape == quarry.CAMERA.shape and mask.sum() == 2


def test_validation_rejects_mixed_model_and_timing(monkeypatch, tmp_path):
    from pathlib import Path
    from rover_replay.records import canonical, digest

    doc = tmp_path / "visibility"
    doc.mkdir()
    key = "visible"
    monkeypatch.setattr(fit, "load", lambda study: (None, None, None, key))
    result, truth, unseen = example()
    query = dict(index=0, **compare.measure(result, truth, unseen))
    summary = compare.summarize([query])
    hashes = []
    for seed in TEST:
        raw = canonical(
            dict(
                seed=seed,
                model=key,
                code=digest(Path(compare.__file__).read_bytes()),
                failed_map=None,
                requested=[0],
                no_candidates=[],
                queries=[query],
                summary=summary,
            )
        )
        (doc / f"site-{seed}.json").write_bytes(raw)
        hashes.append(digest(raw))
        (doc / f"site-{seed}-time.json").write_bytes(
            canonical(dict(measurements=hashes[-1], queries=[dict(index=0)]))
        )
    expected = dict(
        model=key, sites=hashes, **compare.decide({k: summary for k in TEST})
    )
    target = doc / "decision.json"
    target.write_bytes(canonical(expected))
    assert compare.validate(tmp_path) == expected
    target.write_bytes(canonical(dict(expected, model="different")))
    with pytest.raises(ValueError, match="decision"):
        compare.validate(tmp_path)
    target.write_bytes(canonical(expected))
    (doc / f"site-{TEST[0]}-time.json").write_bytes(
        canonical(dict(measurements=hashes[-1], queries=[dict(index=0)]))
    )
    with pytest.raises(ValueError, match="evidence"):
        compare.validate(tmp_path)
