"""Small checks for calibrated risk, evidence age and refusal accounting."""

import numpy as np
import pytest

from stereo_quality.data import Images
from ... import quarry, synthetic
from ...surfaces import DEV as SURFACE_DEV, TRAIN as SURFACE_TRAIN, TEST as SURFACE_TEST
from ...test_geometry import CAMERA, full, plane
from ...test_quality import reliability
from .. import TRAIN as BASE_TRAIN, DEV as BASE_DEV, TEST as BASE_TEST
from . import ARMS, DEV, TRAIN, TEST, calibrate, history, study


def test_distinct_terrain_and_shutter_loss():
    used = (
        TRAIN
        + DEV
        + TEST
        + BASE_TRAIN
        + BASE_DEV
        + BASE_TEST
        + SURFACE_TRAIN
        + SURFACE_DEV
        + SURFACE_TEST
        + synthetic.TRAIN
        + synthetic.DEV
        + synthetic.TEST
        + (quarry.DEMO,)
    )
    assert len(set(used)) == len(used)
    with pytest.raises(ValueError, match="split"):
        next(study.sequence(TEST[0], None))
    with pytest.raises(ValueError, match="split"):
        next(study.sequence(TRAIN[0], None, {}))
    pair = plane()
    changed = study.perturb(pair, 3)
    assert np.array_equal(changed.right, pair.right)
    assert not np.array_equal(changed.left, pair.left)
    blank = Images(pair.camera, np.zeros_like(pair.left), pair.right)
    assert not study.perturb(blank, 8).left.any()


def test_direct_projections_and_retained_age():
    model = reliability()
    state = history.update(plane(), None)
    for i in range(1, 5):
        query = plane(i)
        item = history.observe(state, query.left, model)
        assert item.reason is None
        assert item.rows.shape == (len(item.indices), len(history.FEATURES))
        assert len(item.older) == min(2, i)
        blocks = item.rows[:, -9:].reshape(-1, 3, 3)
        assert np.all(blocks[:, : min(i, 3), 2].mean(axis=0) > 0.8)
        if i < 3:
            assert not blocks[:, i:].any()
        state = history.update(query, item)
    blank = Images(CAMERA, np.zeros(CAMERA.shape, np.uint8), query.right)
    refused = history.observe(state, blank.left, model)
    assert refused.reason is not None
    reset = history.update(blank, refused)
    assert not reset.older and np.array_equal(reset.history.pair.left, blank.left)
    assert history.observe(reset, plane(5).left, model).reason


def test_score_calibration_uses_identical_fixed_map_and_tracks_gaps():
    state = history.update(plane(), None)
    item = history.observe(state, plane(2).left, reliability())
    models = {
        name: calibrate.Model("platt", dict(coefficients=np.array([1, 0], np.float32)))
        for name in ARMS[1:]
    }
    before = item.step.right_prior.d.copy()
    output, _ = study.predict(models, item, 0)
    truth = full(12).d
    nominal = study.scores(item, output, truth)
    bad = study.scores(item, output, np.zeros_like(truth))
    assert nominal["arms"]["local"]["brier"] < bad["arms"]["local"]["brier"]
    np.testing.assert_array_equal(before, item.step.right_prior.d)
    none = dict(status="lost", pixels=truth.size, hits=0)
    summary = study.summarize([bad, none])
    assert summary["support"] == len(item.indices) / (2 * truth.size)
    assert summary["arms"]["temporal"]["failure"] == 1
    assert study.summarize([none])["arms"]["temporal"]["failure"] is None


def test_local_ablation_and_numeric_fits(monkeypatch):
    monkeypatch.setattr(calibrate, "EPOCHS", 2)
    rng = np.random.default_rng(2040)
    x = rng.normal(size=(1024, len(history.FEATURES))).astype(np.float32)
    y = (x[:, 0] + x[:, -1] > 0).astype(np.float32)
    selected = calibrate.scalar(x, y)
    assert np.min(selected.predict(x)) > 0
    for kind in ("local", "temporal"):
        model, trace = calibrate.residual(kind, (x[:768], y[:768]), (x[768:], y[768:]))
        assert len(trace) == 2
        reloaded = calibrate.Model(
            kind, {k: np.array(v, np.float32) for k, v in model.export().items()}
        )
        perturbed = x.copy()
        perturbed[:, len(history.LOCAL) :] *= -1
        assert np.array_equal(model.predict(x), reloaded.predict(perturbed)) == (
            kind == "local"
        )


def test_decision_cannot_hide_empty_acceptance_or_coverage_loss():
    def example():
        return {
            "arms": {
                k: dict(
                    coverage=0.5,
                    brier=0.1 if k == "temporal" else 0.2,
                    bad25=0.01 if k == "temporal" else 0.02,
                    failure=0.04,
                )
                for k in ARMS
            }
        }

    sites = {s: dict(compound=example(), clean=example()) for s in TEST}
    assert study.decision(sites)["prefer_temporal"]
    sites[TEST[0]]["clean"]["arms"]["temporal"]["coverage"] = 0.01
    assert not study.decision(sites)["prefer_temporal"]
    sites[TEST[0]]["compound"]["arms"]["temporal"]["failure"] = None
    assert not study.decision(sites)["prefer_temporal"]
