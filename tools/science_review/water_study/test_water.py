"""Small tests independent of the downloaded worksheet."""

from datetime import datetime
import json
from pathlib import Path

import numpy as np
import pytest

from tools.science_review.water_study import water as w


def sample(day, uv, doc):
    return dict(
        site="SC3",
        date=datetime(2018, 7, day),
        r_ABS_254_nm=uv,
        r_DOC_mg_l=doc,
        p_ABS_254_nm=90,
        p_DOC_mg_l=95,
        SUVA=150,
    )


def test_matrix_specific_pairing_and_exclusions():
    rows = [
        sample(i + 1, *pair)
        for i, pair in enumerate([(2, 4), (None, None), (None, 3), (5, None), (0, 10), (13.5, 42)])
    ]
    a, audit = w.select(rows, "runoff")
    assert audit["excluded"] == dict(both_missing=1, uv_missing=1, doc_missing=1, zero_uv=1)
    assert audit["retained"] == 2
    np.testing.assert_array_equal(a.uv, [2, 13.5])
    np.testing.assert_array_equal(a.doc, [4, 42])
    p, _ = w.select(rows, "porewater")
    np.testing.assert_array_equal(p.doc, np.full(len(rows), 95))
    with pytest.raises(ValueError, match="duplicate"):
        w.select(rows + rows[:1], "runoff")
    with pytest.raises(ValueError, match="invalid paired"):
        w.select([sample(1, np.inf, 4)], "runoff")


def test_linear_extrapolates_isotonic_clamps():
    x = np.array([1.0, 2.0, 3.0])
    y = 5 + x * 10
    pred = w.predict(x, y, np.array([0.0, 1.5, 4.0]))
    np.testing.assert_allclose(pred["linear"], [5, 20, 45])
    np.testing.assert_allclose(pred["isotonic"], [15, 20, 35])
    np.testing.assert_allclose(pred["mean"], [25] * 3)


def test_isotonic_weights_ties_before_pooling_adjacent_violations():
    uv = np.array([1, 1, 3, 2, 1])
    doc = np.array([2, 6, 9, 0, 4])
    pred = w.isotonic(uv, doc, np.array([0, 1, 2, 2.5, 3, 4]))
    np.testing.assert_allclose(pred, [3, 3, 3, 6, 9, 9])


@pytest.mark.parametrize("split,key", [("site", "S3"), ("region", "central")])
def test_withheld_reference_cannot_change_own_predictions(split, key):
    sites = np.repeat(["F5", "FC5", "S3", "SC3"], 3)
    uv = np.arange(1.0, len(sites) + 1)
    doc = 3 * uv + np.sin(uv)
    withheld = sites == "S3" if split == "site" else np.isin(sites, ["S3", "SC3"])

    def scores(y):
        records = w.Observations(sites, uv, y)
        return {r["model"]: r["groups"][key] for r in w.holdout(records, split)}

    before, after = scores(doc), scores(doc + withheld * 50)
    for name, values in before.items():
        assert values["n"] == int(withheld.sum())
        assert after[name]["bias"] == pytest.approx(values["bias"] - 50, abs=1e-6)
        if split == "region":
            assert values["outside_range"] == 6


def test_error_sign_negative_r2_constant_reference():
    predicted = np.array([5.0, 6.0])
    outside = np.array([False, True])
    s = w.metrics(np.array([1.0, 2.0]), predicted, outside)
    assert s["bias"] == s["rmse"] == s["mae"] == 4
    assert s["r2"] == -63
    assert w.metrics(np.ones(2), predicted, outside)["r2"] is None


def test_saved_scores_account_for_every_group():
    report = json.loads(Path(__file__).with_name("summary.json").read_text(encoding="utf-8"))
    assert len(report["results"]) == 12
    for r in report["results"]:
        audit = report["selection"][r["matrix"]]
        n = {"runoff": 665, "porewater": 319}[r["matrix"]]
        assert n == audit["retained"] == r["overall"]["n"]
        assert n + sum(audit["excluded"].values()) == audit["source_rows"] == 717
        g = r["groups"]
        assert set(g) == set(w.REGION if r["split"] == "site" else w.REGIONS)
        assert sum(v["n"] for v in g.values()) == n
        assert sum(v["outside_range"] for v in g.values()) == r["overall"]["outside_range"]
        rmse = np.sqrt(sum(v["n"] * v["rmse"] ** 2 for v in g.values()) / n)
        assert rmse == pytest.approx(r["overall"]["rmse"], abs=1e-6)


def test_exported_points_rebuild_all_group_metrics_and_detect_changes():
    sites = np.repeat(list(w.REGION), 3)
    uv = np.arange(1.0, len(sites) + 1) / 7
    data = w.Observations(sites, uv, uv**2 + 1)
    results = [
        dict(matrix="runoff", **r) for split in ("site", "region") for r in w.holdout(data, split)
    ]
    summary = {"results": results}
    points = json.loads(json.dumps(w.examples({"runoff": (data, {})})))
    assert points["license"] == w.LICENSE
    assert points["source"] == w.SOURCE
    assert points["attribution"] and points["changes"]
    assert points["runoff"][0]["uv"] == uv[0]
    assert len(points["runoff"][0]) == 9
    w.check_examples(points, summary)
    points["runoff"][3]["region_isotonic"] += 25
    with pytest.raises(ValueError, match="scores"):
        w.check_examples(points, summary)


def test_unexpected_source_bytes_rejected(tmp_path):
    path = tmp_path / "Water_quality.xlsx"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="original Zenodo"):
        w.checked(path, w.WORKBOOK)
