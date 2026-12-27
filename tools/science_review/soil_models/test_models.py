"""Checks use small synthetic fixtures and the aggregate report, no source archive."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from tools.science_review.soil_models import compare, models


def fixture():
    rng = np.random.default_rng(884)
    field = np.repeat(list("ABCDEF"), [8, 10, 9, 12, 7, 10])
    point = np.arange(len(field)) // 2
    axis = np.array([350, 420, 470, 610, 780, 950, 1000, 2500])
    x = rng.uniform(0.05, 0.65, (len(field), len(axis)))
    y = 9 + 8 * x[:, 2] + 5 * x[:, 3] ** 2 + rng.normal(0, 0.2, len(x))
    return compare.Samples(field, point, axis, x, y)


def test_inner_validation_uses_each_entire_training_field_once(monkeypatch):
    s = fixture()
    keep = s.field != "F"
    x = np.column_stack([np.arange(len(keep)), s.reflectance])
    calls = []
    original = models.paths

    def spy(train, y, test):
        train_ids, test_ids = train[:, 0].astype(int), test[:, 0].astype(int)
        np.testing.assert_array_equal(y, s.carbon[train_ids])
        held = np.unique(s.field[test_ids]).tolist()
        assert len(held) == 1
        key = held[0]
        calls.append(key)
        np.testing.assert_array_equal(test_ids, np.flatnonzero(s.field == key))
        expected = (s.field != key) & (keep if key != "F" else True)
        np.testing.assert_array_equal(train_ids, np.flatnonzero(expected))
        return original(train, y, test)

    monkeypatch.setattr(compare, "paths", spy)
    compare.predict_fold(x[keep], s.carbon[keep], s.field[keep], x[~keep])
    assert calls == list("ABCDEF")
    with pytest.raises(ValueError, match="five"):
        compare.select(x, s.carbon, s.field)


def test_ties_prefer_mean_and_first_settings():
    s = fixture()
    use = s.field != "F"
    values = np.full(use.sum(), 4.0)
    predictions, settings, winner = compare.predict_fold(
        s.reflectance[use], values, s.field[use], s.reflectance[~use]
    )
    assert winner == "mean"
    for name, grid in models.SETTINGS.items():
        assert settings[name] == dict(grid[0], inner_rmse=0.0)
        assert np.all(predictions[name] == 4)


def test_selection_adds_sample_errors_instead_of_equal_weighting_fields(monkeypatch):
    # Four tiny fields favor the first setting. Ten observations in E favor the second.
    field = np.repeat(list("ABCDE"), [1, 1, 1, 1, 10])
    x = (field == "E").astype(float)[:, None]

    def fixed_paths(train, y, query):
        result = {
            name: np.full((len(query), len(grid)), 2.0) for name, grid in models.SETTINGS.items()
        }
        result["pls"][:, 0] = query[:, 0]
        result["pls"][:, 1] = 1 - query[:, 0]
        return result

    monkeypatch.setattr(compare, "paths", fixed_paths)
    _, choices, winner = compare.select(x, np.zeros(len(x)), field)
    assert winner == "pls"
    assert choices["pls"]["components"] == 2
    assert choices["pls"]["inner_rmse"] == pytest.approx(np.sqrt(4 / 14), abs=1e-6)


def test_query_rows_cannot_calibrate_each_other():
    s = fixture()
    train, y, test = s.reflectance[:-6], s.carbon[:-6], s.reflectance[-6:]
    first = models.paths(train, y, test)
    extreme = np.vstack([test, np.full(test.shape[1], 100.0)])
    other = models.paths(train, y, extreme)
    for key, values in first.items():
        np.testing.assert_allclose(values, other[key][:-1], atol=1e-7, rtol=1e-7)
    np.testing.assert_array_equal(models.PENALTIES[: len(models.ORIGINAL)], models.ORIGINAL)
    np.testing.assert_array_equal(first["ridge_original_grid"], first["ridge"][:, :9])


def test_brightness_and_pls_agree_with_known_linear_solutions():
    s = fixture()
    x, y, q = s.reflectance[:-6], s.carbon[:-6], s.reflectance[-6:]
    actual = models.brightness(x, y, q)
    expected = np.polyval(np.polyfit(x.mean(1), y, 1), q.mean(1))
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(models.brightness(np.ones_like(x), y, q), y.mean())
    path = models.pls_path(x, y, q)
    X, Q, Y = x - x.mean(0), q - x.mean(0), y - y.mean()
    w = X.T @ Y
    t = X @ w
    first = y.mean() + (Q @ w) * (t @ Y) / (t @ t)
    np.testing.assert_allclose(path[:, 0], first)
    final = y.mean() + Q @ np.linalg.lstsq(X, Y, rcond=None)[0]
    np.testing.assert_allclose(path[:, -1], final)
    np.testing.assert_allclose(path[:, -1], path[:, x.shape[1] - 1])


def test_gaussian_path_matches_direct_solve_with_free_intercept():
    s = fixture()
    x, y, q = s.reflectance[:20], s.carbon[:20], s.reflectance[-6:]
    d = np.sum((x[:, None] - x[None, :]) ** 2, axis=-1)
    e = np.sum((q[:, None] - x[None, :]) ** 2, axis=-1)
    scale = np.median(d[d > 0])
    actual = models.kernel_path(x, y, q)
    for i, config in enumerate(models.SETTINGS["rbf"]):
        if config["penalty"] not in (1.0, 1e-3, 1e-7):
            continue
        k = np.exp(-config["b"] * d / scale)
        c = np.exp(-config["b"] * e / scale)
        regularizer = config["penalty"] * (np.trace(k) - k.sum() / len(k))
        ones = np.ones((len(y), 1))
        system = np.block(
            [
                [k + regularizer * np.eye(len(k)), ones],
                [ones.T, np.zeros((1, 1))],
            ]
        )
        coef = np.linalg.solve(system, np.r_[y, 0.0])
        np.testing.assert_allclose(actual[:, i], c @ coef[:-1] + coef[-1], atol=1e-7)
    with pytest.raises(ValueError, match="distances"):
        models.kernel_path(np.ones_like(x), y, q)


def test_held_labels_and_outside_bands_cannot_influence_selection():
    s = fixture()
    base = compare.evaluate(s)
    shifted = compare.evaluate(replace(s, carbon=s.carbon + (s.field == "D") * 5))
    assert [f for f in base["folds"] if f["field"] == "D"] == [
        f for f in shifted["folds"] if f["field"] == "D"
    ]
    for a, b in zip(base["results"], shifted["results"], strict=True):
        expected = a["fields"]["D"]["bias"] - 5
        assert b["fields"]["D"]["bias"] == pytest.approx(expected, abs=1e-6)
    x = s.reflectance.copy()
    x[:, (s.wavelength < 420) | (s.wavelength > 780)] = 0.1
    restricted = compare.evaluate(replace(s, reflectance=x))
    for group in ("folds", "results"):
        assert [r for r in base[group] if r["window"] == "visible"] == [
            r for r in restricted[group] if r["window"] == "visible"
        ]


def test_aggregate_scores_and_inner_winners_are_consistent():
    report = json.loads(Path(__file__).with_name("summary.json").read_text())
    assert (report["n"], report["points"]) == (386, 188)
    assert len(report["results"]) == 21 and len(report["folds"]) == 18
    for row in report["results"]:
        groups = list(row["fields"].values())
        assert [g["n"] for g in groups] == [70, 70, 70, 70, 53, 53]
        assert [g["points"] for g in groups] == [35, 31, 32, 33, 27, 30]
        rmses = np.array([g["rmse"] for g in groups])
        assert row["mean_field_rmse"] == pytest.approx(rmses.mean(), abs=1e-6)
        assert row["worst_field_rmse"] == rmses.max()
        pooled = np.average(rmses**2, weights=[g["n"] for g in groups])
        assert row["overall"]["rmse"] == pytest.approx(np.sqrt(pooled), abs=1e-6)
    lookup = {(r["window"], r["model"]): r["fields"] for r in report["results"]}
    for f in report["folds"]:
        w, key, winner = f["window"], f["field"], f["inner_choice"]
        scores = f["settings"]
        assert f["train_n"] + f["test_n"] == 386
        assert winner in models.FAMILIES
        assert scores[winner]["inner_rmse"] == min(scores[k]["inner_rmse"] for k in models.FAMILIES)
        assert lookup[w, "inner_choice"][key] == lookup[w, winner][key]
