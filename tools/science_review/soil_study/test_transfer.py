"""Small grouped fixtures and integrity checks, without the third-party dataset."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from tools.science_review.soil_study import transfer as t


def sample():
    rng = np.random.default_rng(173)
    field = np.repeat(list("ABCDEF"), 16)
    point = np.tile(np.repeat(np.arange(8), 2), 6)
    axis = np.array([350, 420, 500, 600, 780, 1000, 2500])
    x = rng.uniform(0.1, 0.5, (len(field), len(axis)))
    y = 10 + 7 * x[:, 2] + 15 * x[:, -1] + (field == "C") * 2
    return t.Samples(field, point, axis, x, y)


def row(summary, split, window):
    (found,) = (r for r in summary["results"] if (r["split"], r["window"]) == (split, window))
    return found


@pytest.mark.parametrize("split", ["field", "location"])
def test_partition_is_disjoint_and_label_independent(split):
    s = sample()
    assigned = t.outer(s.field, s.point, split)
    assert set(assigned) == set(range(6))
    for i in range(6):
        test = set(zip(s.field[assigned == i], s.point[assigned == i]))
        train = set(zip(s.field[assigned != i], s.point[assigned != i]))
        assert test.isdisjoint(train)
        assert len({field for field, _ in test}) == (1 if split == "field" else 6)
        fields, points = s.field[assigned != i], s.point[assigned != i]
        inner = t.locations(fields, points, 5)
        for key in set(zip(fields, points)):
            assert len(set(inner[(fields == key[0]) & (points == key[1])])) == 1
    perm = np.random.default_rng(17).permutation(len(assigned))
    np.testing.assert_array_equal(assigned[perm], t.outer(s.field[perm], s.point[perm], split))


def test_unequal_repeated_depths_together():
    sizes = [1, 6, 3, 2, 2, 1, 5]
    point = np.repeat(np.arange(len(sizes)), sizes)
    groups = t.locations(np.repeat("A", len(point)), point, 6)
    assert set(groups) == set(range(6))
    assert all(len(set(groups[point == i])) == 1 for i in range(len(sizes)))
    with pytest.raises(ValueError):
        t.locations(np.array(["A"]), np.array([1]), 2)


def test_ridge_matches_primal_solution_and_centering():
    s = sample()
    train, test = s.reflectance[10:], s.reflectance[:10]
    y = s.carbon[10:]
    centered = train - train.mean(0)
    gram = centered.T @ centered
    path = t.ridge_path(train, y, test, t.PENALTIES)
    for i, ratio in enumerate(t.PENALTIES):
        penalty = ratio * np.trace(gram)
        coef = np.linalg.solve(gram + penalty * np.eye(len(gram)), centered.T @ (y - y.mean()))
        expected = (test - train.mean(0)) @ coef + y.mean()
        np.testing.assert_allclose(path[:, i], expected, atol=1e-7, rtol=1e-7)
    # Appending an extreme test case must not alter any other prediction.
    larger = np.vstack([test, np.full(test.shape[1], 1000)])
    np.testing.assert_allclose(t.ridge_path(train, y, larger, t.PENALTIES)[:-1], path)


def test_withheld_field_labels_cannot_change_its_predictions_or_penalty():
    s = sample()
    first = t.evaluate(s)
    changed = t.evaluate(replace(s, carbon=s.carbon + (s.field == "C") * 50))
    for window in ("none", "visible", "full"):
        old = row(first, "field", window)["fields"]["C"]
        new = row(changed, "field", window)["fields"]["C"]
        assert new["bias"] == pytest.approx(old["bias"] - 50, abs=1e-6)
    assert [f for f in first["folds"] if f["fields"] == ["C"]] == [
        f for f in changed["folds"] if f["fields"] == ["C"]
    ]


def test_visible_model_ignores_other_wavelengths():
    s = sample()
    x = s.reflectance.copy()
    x[:, [0, -2, -1]] = 0.3
    first, changed = t.evaluate(s), t.evaluate(replace(s, reflectance=x))
    for split in ("location", "field"):
        assert row(first, split, "visible") == row(changed, split, "visible")
        assert row(first, split, "full") != row(changed, split, "full")


def test_metrics_negative_and_undefined_r2():
    field, point = np.array(["A", "A"]), np.array([1, 1])
    metrics = t.metrics(np.array([1.0, 3.0]), np.array([0.0, 0.0]), field, point)
    assert metrics == dict(n=2, points=1, rmse=2.236068, mae=2, bias=-2, r2=-4)
    assert t.metrics(np.ones(2), np.zeros(2), field, point)["r2"] is None
    with pytest.raises(ValueError):
        t.metrics(np.ones(2), np.array([0, np.nan]), field, point)


def test_wrong_release_and_invalid_spectra_fail(tmp_path):
    archive = tmp_path / "unrecognized.zip"
    archive.write_bytes(b"not a Zenodo dataset")
    with pytest.raises(ValueError, match="Zenodo"):
        t.read(archive)
    s = sample()
    s.reflectance[0, 1] = np.nan
    with pytest.raises(ValueError):
        t.evaluate(s)


def test_evaluation_baseline_only_uses_training_carbon():
    s = sample()
    report = t.evaluate(s)
    for key in np.unique(s.field):
        pick = s.field == key
        expected = s.carbon[~pick].mean() - s.carbon[pick].mean()
        assert row(report, "field", "none")["fields"][key]["bias"] == pytest.approx(
            expected, abs=1e-6
        )


def test_saved_summary_has_correct_field_weighting():
    report = json.loads(Path(t.__file__).with_name("summary.json").read_text())
    assert (report["n"], report["points"], len(report["folds"])) == (386, 188, 24)
    assert len(report["results"]) == 6
    for r in report["results"]:
        fields = list(r["fields"].values())
        assert [s["n"] for s in fields] == [70, 70, 70, 70, 53, 53]
        assert [s["points"] for s in fields] == [35, 31, 32, 33, 27, 30]
        for metric in ("rmse", "bias", "mae"):
            power = 2 if metric == "rmse" else 1
            combined = sum(s[metric] ** power * s["n"] for s in fields) / 386
            assert r["overall"][metric] == pytest.approx(combined ** (1 / power), abs=1e-6)
    full = row(report, "field", "full")
    assert full["fields"]["C"]["r2"] < 0 and full["fields"]["F"]["r2"] < 0
