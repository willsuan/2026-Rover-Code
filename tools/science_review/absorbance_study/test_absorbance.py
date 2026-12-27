"""Numerical checks plus optional source-level replication of the teaching study."""

from itertools import combinations
import json
import os
from pathlib import Path

import numpy as np
import pytest

from . import audit, export_fit, models, study

WORKBOOK = os.environ.get("ROVER_HARVEY_WORKBOOK")
original = pytest.mark.skipif(
    not WORKBOOK, reason="Set ROVER_HARVEY_WORKBOOK to the unmodified source."
)


def toy():
    nm = np.array([405, 430, 456, 511, 603, 720.5, 803.9])
    y = np.vstack((np.eye(4), [i + j for i, j in combinations(np.eye(4), 2)]))
    basis = np.random.default_rng(43).uniform(0.1, 0.7, (4, len(nm)))
    return nm, np.dot(y, basis), y, basis


def test_additive_mixtures_recover_components_and_isolate_pure_rows():
    nm, x, y, basis = toy()
    x[-1] *= 100
    np.testing.assert_allclose(models.single_basis(x, y), basis)
    targets = np.array([[0, 0, 0.44, 1.1], [0, 0.75, 0.21, 0], [0.2, 0.3, 0.4, 0.5]])
    result = models.predict(models.Candidate("Single standards"), nm, x, y, np.dot(targets, basis))
    np.testing.assert_allclose(targets, result, atol=1e-12)
    with pytest.raises(ValueError, match="single standard"):
        models.single_basis(x[1:], y[1:])


def test_small_nnls_handles_zero_negative_and_duplicate_channels():
    base = np.array([[1.0, 0], [0, 1], [1, 0]])
    v = np.array([[1.0, -2], [2, 1], [0, 0], [-1, -2]])
    coef, loss = models.unmix(base, v)
    assert (coef >= 0).all()
    np.testing.assert_allclose(np.dot(coef, base), np.maximum(0, v))
    np.testing.assert_allclose(loss, [2, 0, 0, np.sqrt(5)])
    with pytest.raises(ValueError):
        models.unmix(np.eye(5), np.eye(5))


def test_linear_background_removal_uses_physical_wavelengths():
    nm, x, _, _ = toy()
    baseline = 1.7 + nm * 0.025
    residual = models.background(nm, x)
    np.testing.assert_allclose(residual, models.background(nm, x + baseline), atol=1e-12)
    np.testing.assert_allclose(residual.mean(1), 0, atol=1e-12)
    np.testing.assert_allclose(np.dot(residual, nm), 0, atol=1e-10)
    np.testing.assert_allclose(study.shifted(nm, nm[None, :]), [np.minimum(nm + 4, nm[-1])])


def test_nearest_angle_has_a_structural_limit():
    nm, x, y, basis = toy()
    p = models.nearest(x, y, [basis[0] * 2, basis.sum(0)])
    np.testing.assert_allclose(p[0], [2, 0, 0, 0])
    assert (p > 0).sum(1).max() <= 2
    with pytest.raises(ValueError):
        models.nearest(np.zeros_like(x), y, x)


def test_pair_selection_withholds_each_whole_pair_and_keeps_singles():
    nm, x, y, _ = toy()
    pair = np.where((y > 0).sum(1) == 2)[0]
    x, y = np.vstack([x, x[pair] * 0.3]), np.vstack([y, y[pair] * 0.3])
    seen = np.zeros(len(y), dtype=int)
    folds = list(models.pair_folds(y))
    assert len(folds) == 6
    for train, val in folds:
        assert train[:4].all() and val.sum() == 2 and (train == ~val).all()
        assert not any(np.array_equal(a > 0, b > 0) for a in y[train] for b in y[val])
        seen += val
    np.testing.assert_array_equal(seen, (y > 0).sum(1) == 2)
    with pytest.raises(ValueError, match="incomplete"):
        list(models.pair_folds(y[:5]))
    with pytest.raises(ValueError, match="singles"):
        list(models.pair_folds(np.vstack([y, np.ones(4)])))
    with pytest.raises(ValueError, match="development"):
        export_fit.frozen(nm, x, np.vstack([y, np.ones(4)]), {})


def test_pls_and_ridge_export_reproduces_centered_training_only_fit():
    nm, x, y, basis = toy()
    test = np.dot(np.array([[0.17, 0.81, 0.65, 0], [0.43, 0.73, 0.31, 0.13]]), basis)
    for method, setting in [("Ridge", 0.01), ("PLS", 4)]:
        for detrend in [True, False]:
            variant = models.Candidate(method, detrend, setting)
            model = export_fit.frozen(nm, x, y, {method: variant})["models"][method]
            data = models.background(nm, test) if detrend else test
            computed = np.maximum(
                0, np.dot(data, np.array(model["weights"]).T) + model["intercept"]
            )
            result = models.predict(variant, nm, x, y, test)
            np.testing.assert_allclose(result, computed, atol=1e-10)
            np.testing.assert_allclose(result[0], models.predict(variant, nm, x, y, test[:1])[0])
            if method == "PLS" and not detrend:
                np.testing.assert_allclose(result[0], [0.17, 0.81, 0.65, 0], atol=1e-12)


def test_threshold_boundary_and_largest_error():
    actual = np.array([[0.05, 0, 0, 0.5], [0, 0.04, 0.2, 0.3]])
    result = study.assess(actual, actual * np.array([1.0, 1.0, 1.0, 1.5]))
    assert result["worst_cell_pct_scale"] == 25
    assert result["presence"]["0.05"] == {"exact": 1, "missed": 1, "spurious": 0}
    assert result["presence"]["0.025"]["exact"] == 2


def test_unknown_workbook_fails_before_parsing(tmp_path):
    workbook = tmp_path / "other.xlsx"
    workbook.write_bytes(b"different release")
    with pytest.raises(ValueError, match="revision 1"):
        study.load(workbook)


@original
def test_exact_source_shape_and_label_directions():
    nm, x, y, scales = study.load(Path(WORKBOOK))
    assert x.shape == (80, 635) and (x < 0).sum() == 683
    assert nm[0] == 380.5 and nm[-1] == 899.5
    np.testing.assert_allclose(scales, [0.05, 0.1, 0.0375, 0.13])
    info = audit.audit(Path(WORKBOOK))
    assert info["flagged"] == list(range(72, 82))
    assert info["sensitivity_choice"] == {"method": "PLS", "setting": 8, "detrend": False}
    assert info["error_share"] == pytest.approx(0.861429, abs=1e-6)


@original
def test_workbook_reproduces_every_metric_and_evaluation_group():
    expected = json.loads(Path(__file__).with_name("metrics.json").read_text())
    result, demo = study.run(Path(WORKBOOK))

    def compare(a, b):
        if isinstance(a, dict):
            assert a.keys() == b.keys()
            for k in a:
                compare(a[k], b[k])
        elif isinstance(a, list):
            assert len(a) == len(b)
            for x, y in zip(a, b):
                compare(x, y)
        elif isinstance(a, float):
            assert a == pytest.approx(b, rel=1e-7, abs=1e-7)
        else:
            assert a == b

    compare(expected, result)
    for name in ["full", "visible"]:
        selected = result[name]
        assert selected["selected"] == "Single standards"
        assert len(selected["methods"]) == 5
        assert len(demo[name]["cases"]) == 30
        assert sum(v["refused_unknown"] for v in selected["missing_component"].values()) == 62
        assert sum(v["refused_known"] for v in selected["missing_component"].values()) == 0
        assert all(sum(t > 0 for t in c["actual"]) in (3, 4) for c in demo[name]["cases"])
        assert len(demo[name]["models"]["Nearest angle"]["labels"]) == 50
