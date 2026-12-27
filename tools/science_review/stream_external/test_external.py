"""Pin external optical units and verify transfer, exclusions and lack of target leakage."""

from dataclasses import replace
import json
import os
from pathlib import Path

import numpy as np
import pytest

from . import archive as a
from . import study as s


@pytest.fixture(scope="module")
def inputs():
    forest = os.getenv("ROVER_STREAM_SOURCES")
    coast = os.getenv("ROVER_COASTAL_CSV")
    if not forest or not coast:
        pytest.skip("Set ROVER_COASTAL_CSV and ROVER_STREAM_SOURCES for external replication")
    return s.forest.read(Path(forest)), a.read(Path(coast))


def sample_rows():
    base = "Atchafalaya,Osburn,demo,20070510,2007,05,1,2,0300,0,5,35,NaN,100,"
    return [a.HEADER] + [f"{base}{w},{(600 - w) * 0.01:.4f}" for w in range(250, 751)]


def test_convert_micromoles_once_preserve_signed_absorption_and_order():
    header, *metadata = sample_rows()
    result = a.parse("\n".join([header, *reversed(metadata)]))
    assert len(result.doc) == 1 and result.doc[0] == pytest.approx(1.2011)
    assert result.curves.shape == (1, 451)
    np.testing.assert_allclose(result.curves[0], np.arange(350, -101, -1) * 0.01)
    assert result.curves[0, s.A] == pytest.approx(3.46)
    assert a.processing_check(result.curves)["both_rises_and_falls_over_0.001"] == 0


def test_reject_mixed_labels_missing_channels_and_duplicate_rows():
    rows = sample_rows()
    bad_label = rows[-1].replace(",100,", ",120,")
    for bad in (rows[:-1], [*rows, rows[1]], [*rows[:-1], bad_label], rows[1:]):
        with pytest.raises(ValueError):
            a.parse("\n".join(bad))
    with pytest.raises(ValueError, match="Non-finite"):
        a.parse("\n".join(rows).replace(",250,3.5000", ",250,NaN"))


def test_refuse_wrong_release():
    with pytest.raises(ValueError, match="unchanged"):
        a.read(Path(__file__))


def test_coastal_targets_and_2025_forest_records_are_never_features(inputs):
    data, coast = inputs
    report, expected = s.evaluate(data, coast)
    future = data.dates >= s.date(2025, 1, 1)
    x = data.coefficients.copy()
    y = data.doc.copy()
    x[future] = np.nan
    y[future] = np.nan
    alt = replace(coast, doc=coast.doc + 12, salinity=np.zeros_like(coast.salinity))
    changed, output = s.evaluate(replace(data, coefficients=x, doc=y), alt)
    assert report["groups"] != changed["groups"]
    for key in s.MODELS:
        np.testing.assert_array_equal(expected[key], output[key])


def test_predictions_do_not_depend_on_neighboring_external_spectra(inputs):
    data, coast = inputs
    x, y = s.training(data)
    full = s.forecast(x, y, coast.curves)
    single = s.forecast(x, y, coast.curves[:1])
    for name in s.MODELS:
        np.testing.assert_allclose(single[name], full[name][:1], atol=1e-10)
    with pytest.raises(ValueError, match="451"):
        s.forecast(x, y, coast.curves[:, :350])
    with pytest.raises(ValueError, match="finite"):
        s.forecast(x, y, np.full_like(coast.curves, np.nan))


def test_direct_line_and_both_pls_fits_match_independent_calculations(inputs):
    data, coast = inputs
    x, y = s.training(data)
    z = coast.curves
    actual = s.forecast(x, y, z)
    np.testing.assert_allclose(actual["uv254"], np.polyval(np.polyfit(x[:, 4], y, 1), z[:, 4]))
    # Independent centered solve in the span of the two response directions.
    X = x - x.mean(axis=0)
    t = y - y.mean()
    w = X.T @ t
    q = np.linalg.qr(np.column_stack([w, X.T @ (X @ w)]))[0]
    ols = np.linalg.lstsq(X @ q, t, rcond=None)[0]
    np.testing.assert_allclose(actual["pls2"], y.mean() + (z - x.mean(axis=0)) @ q @ ols, atol=1e-9)
    # Independent uncentered iterative score extraction.
    X = x.copy()
    Q = z.copy()
    target = y.copy()
    expected = np.zeros(len(z))
    for _ in range(2):
        w = X.T @ target
        w /= np.linalg.norm(w)
        score = X @ w
        test_score = Q @ w
        slope = (target @ score) / (score @ score)
        loading = (X.T @ score) / (score @ score)
        expected += slope * test_score
        X -= np.outer(score, loading)
        Q -= np.outer(test_score, loading)
        target -= slope * score
    np.testing.assert_allclose(actual["post_zero"], expected, rtol=0, atol=1e-9)


def test_all_paired_rows_and_impossible_estimates_are_in_the_report(inputs):
    data, coast = inputs
    report, output = s.evaluate(data, coast)
    assert report == json.loads(s.REFERENCE.read_text(encoding="utf8"))
    groups = report["groups"]
    all_rows = groups["All"]
    assert all_rows["n"] == 234
    assert all_rows["dates"] == 11
    assert all_rows["uv254_vs_training"] == {"below": 199, "inside": 35, "above": 0}
    assert all_rows["lab_vs_training"] == {"below": 129, "inside": 105, "above": 0}
    assert sum(groups[k]["n"] for k in a.CAMPAIGNS) == 234
    assert sum(g["n"] for key, g in groups.items() if "salinity" in key) == 234
    assert report["unmet_criteria"] == ["negative"]
    rows = list(s.predictions(coast, output))
    assert len(rows) == len({(row["campaign"], row["station"]) for row in rows}) == 234
    assert len([r for r in rows if r["pls2"] < 0]) == 3
    negative = [r for r in rows if r["post_zero"] < 0]
    assert len(negative) == 1 and negative[0]["station"] == "sample-090"
    assert negative[0]["lab_mg_l"] == pytest.approx(0.7146545)
    for key in s.MODELS:
        errors = [r[key] - r["lab_mg_l"] for r in rows]
        assert all_rows["models"][key]["rmse"] == pytest.approx(
            np.sqrt(np.mean(np.square(errors))), abs=5.1e-7
        )
    for location in a.CAMPAIGNS:
        scores = groups[location]["models"]
        assert scores["post_zero"]["rmse"] < scores["pls2"]["rmse"]
    assert all_rows["models"]["uv254"]["rmse"] < all_rows["models"]["post_zero"]["rmse"]
