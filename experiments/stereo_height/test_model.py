"""Cross-checkpoint, scene pairing and image availability regressions."""

from types import SimpleNamespace

import numpy as np
import pytest

from hazard_map import blocks, features, predict
from rover_replay.records import canonical, digest
from single_survey import evaluate as survey, model as original

from . import contrast, evaluate, measure, model


def save(folder, arm):
    rng = np.random.default_rng(117)
    params = {
        k: rng.normal(0, 0.08, s).astype("f4")
        for k, s in predict.layout("context").items()
    }
    blob = blocks.encode(params)
    (folder / "weights.npz").write_bytes(blob)
    meta = dict(
        **model.schema(arm),
        weights=digest(blob),
        context=model.context(),
        recipe=dict(seed=original.SEED, batch_size=original.BATCH, epochs=2),
        history=[
            dict(epoch=k, iou=0.6, objective=1.0, mae_m=0.001, threshold=65)
            for k in (1, 2)
        ],
        threshold=65,
        epoch=1,
    )
    (folder / "model.json").write_bytes(canonical(meta) + b"\n")
    return meta


@pytest.mark.parametrize("arm", measure.ARMS)
def test_appearance_requires_trained_channels(tmp_path, arm):
    doc = save(tmp_path, arm)
    m = model.Model.load(tmp_path, arm)
    missing = m.image(np.full((2, *measure.S.SHAPE), 127, "u1"))
    assert (
        not missing.risk.any() and not missing.height.any() and not missing.raised.any()
    )
    x = np.zeros((2, *features.SHAPE), "f2")
    y = np.zeros((2, 6, *features.PLAN), "f2")
    y[1] = 0.5
    a = m.batch(x, y, np.ones(2, bool))
    assert np.array_equal(a.risk[0], a.risk[1]) == (arm != "agreement")
    x[1, measure.SPARE] = 1
    y.fill(0)
    a = m.batch(x, y, np.ones(2, bool))
    assert np.array_equal(a.risk[0], a.risk[1]) == (arm != "depth")
    with pytest.raises(ValueError):
        model.Model.load(tmp_path, "depth" if arm != "depth" else "reduced")
    for key, value in (
        ("epoch", 2),
        ("channels", list(reversed(doc["channels"]))),
        ("threshold", 55),
        ("context", dict(doc["context"], matcher="unknown")),
    ):
        (tmp_path / "model.json").write_bytes(
            canonical(dict(doc, **{key: value})) + b"\n"
        )
        with pytest.raises(ValueError):
            model.Model.load(tmp_path, arm)


def test_paired_repeats_and_denominators():
    rng = np.random.default_rng(502)
    rows = {
        k: rng.integers(1, 20, (52, 11))
        for k in ("depth", "agreement", "tuned", "reduced", "frozen")
    }
    expected = survey.paired(
        {"rays": rows["agreement"], "depth": rows["depth"]}, samples=252
    )
    result = contrast.paired(rows, baseline=rows, samples=252)
    for k, v in expected.items():
        assert result[k.replace("rays_", "agreement_")] == v
    assert result["change_in_gap.iou"] == dict(value=0.0, interval95=[0.0, 0.0])
    rows["agreement"][:, 3] = 0
    assert contrast.paired(rows, samples=42)["agreement_vs_depth.precision"] == dict(
        value=None, interval95=None
    )
    changed = {k: v.copy() for k, v in rows.items()}
    changed["agreement"][1, 2] += 1
    with pytest.raises(ValueError):
        contrast.paired(changed, baseline=rows)
    rows["depth"] = rows["depth"][:-1]
    with pytest.raises(ValueError):
        contrast.paired(rows)


def test_missing_plane_cannot_propose():
    q = SimpleNamespace(
        observed=np.array([False]),
        single=np.zeros((1, 2, *features.PLAN)),
        height=np.full((1, *features.PLAN), 0.1, "f4"),
    )
    diag = evaluate.support(q)
    assert diag["no_plane"] == 1 and diag["positives_unmeasured"]["value"] == 1.0
    with pytest.raises(ValueError, match="without plane"):
        evaluate.score(q, [("single", q.height > 0.09, q.height)])
