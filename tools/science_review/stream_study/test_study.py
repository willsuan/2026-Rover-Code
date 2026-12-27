"""Public stream labels stay outside the fit on each held-out test block."""

import csv
from datetime import date
import json
import os
from pathlib import Path

import numpy as np
import pytest

from tools.science_review.stream_study import study as s


@pytest.fixture
def dataset():
    source = os.getenv("ROVER_STREAM_SOURCES")
    if not source:
        pytest.skip("Set ROVER_STREAM_SOURCES to HF459 v1")
    return s.read(Path(source))


def test_pair_by_lab_and_date_and_keep_negative_coefficients():
    day = "2024-06-07"
    record = {"date": day, "lab": "Fichot", "DOC": "1000"}
    spectrum = {f"ag_{k}": str(k - 251) for k in range(250, 801)}
    spectrum.update(date=day, SUVA_254="excluded", ag_701="excluded")
    lab, x = s.station_pairs([dict(record, lab="HarvardForest", DOC="1"), record], [spectrum])[
        date.fromisoformat(day)
    ]
    assert lab == pytest.approx(12.011)
    np.testing.assert_equal(x, np.arange(-1, 450))
    for labels, curves in [
        ([record, record], [spectrum]),
        ([], [spectrum]),
        ([record], [spectrum, spectrum]),
        ([record], [dict(spectrum, ag_254="NaN")]),
    ]:
        with pytest.raises(ValueError):
            s.station_pairs(labels, curves)


def test_reject_edited_source(tmp_path):
    member = tmp_path / next(iter(s.FILES))
    member.write_text("edited", encoding="utf8")
    with pytest.raises(ValueError, match="original"):
        s.rows(member)


def test_exact_holdouts_keep_both_arthur_stations_together():
    obs = s.Readings(
        np.repeat(["al", "au", "nb"], 4),
        np.tile([date(y, 1, 1) for y in [2022, 2023, 2024, 2025]], 3),
        np.ones(12),
        np.ones((12, 451)),
    )
    for mode, sizes in zip(s.MODES, [[(3, 2), (6, 1)], [(9, 3)], [(4, 8), (8, 4)]]):
        masks = list(s.folds(obs, mode))
        assert [(fit.sum(), test.sum()) for fit, test in masks] == sizes
        for fit, test in masks:
            assert not np.any(fit & test)
            if mode != "same_brooks_2025":
                assert set(obs.brooks[fit]).isdisjoint(obs.brooks[test])
            if mode != "new_brook_all_years":
                assert max(obs.dates[fit]) < min(obs.dates[test])
    with pytest.raises(ValueError):
        list(s.folds(obs, "unspecified"))


def test_public_measurements_and_model_summaries(dataset):
    assert dataset.coefficients.shape == (96, 451)
    assert (dataset.coefficients < 0).sum() == 55
    assert len(np.unique(dataset.coefficients, axis=0)) == 96
    summary = s.evaluate(dataset)
    assert summary == json.loads(s.REFERENCE.read_text(encoding="utf8"))
    raw = s.export(dataset, summary)
    assert len(raw["rows"]) == 96 and "splits" not in raw
    assert set(raw["rows"][0]) == {"values", "date", "lab", "station"}
    primary = summary["splits"][s.MODES[0]]
    assert primary["train_test_sizes"] == [[24, 16], [48, 8]]
    for g in ("Arthur", "Nelson"):
        scores = primary["results"][g]["models"]
        assert scores["pls2"]["rmse"] < scores["uv254"]["rmse"] < scores["ridge"]["rmse"]
    assert primary["results"]["All"]["models"]["pls_from_420"]["rmse"] > 4
    assert primary["results"]["All"]["models"]["pls2"]["negative_estimates"] == 3
    assert primary["results"]["All"]["models"]["pls_from_420"]["negative_estimates"] == 9


@pytest.mark.parametrize("mode", s.MODES)
def test_all_held_predictions_against_separate_krylov_solve(dataset, mode):
    _, predicted = s.score(dataset, mode)
    for fit, held in s.folds(dataset, mode):
        y = dataset.doc[fit]
        for lower in (250, 280, 300, 350, 420):
            x = dataset.coefficients[fit, lower - 250 :]
            z = dataset.coefficients[held, lower - 250 :]
            a = x - x.mean(axis=0)
            b = y - y.mean()
            first = a.T @ b
            directions = np.stack([first, a.T @ (a @ first)], axis=1)
            basis = np.linalg.qr(directions)[0]
            coefficients = np.linalg.lstsq(a @ basis, b, rcond=None)[0]
            actual = y.mean() + (z - x.mean(axis=0)) @ basis @ coefficients
            key = "pls2" if lower == 250 else f"pls_from_{lower}"
            np.testing.assert_allclose(actual, predicted[key][held], rtol=0, atol=1e-9)
        line = np.polyfit(dataset.coefficients[fit, 4], y, 1)
        np.testing.assert_allclose(
            np.polyval(line, dataset.coefficients[held, 4]), predicted["uv254"][held]
        )


def test_export_matches_predictions_without_duplicate_test_rows(dataset, tmp_path, monkeypatch):
    destination = tmp_path / "held.csv"
    examples = tmp_path / "streams.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "study",
            os.environ["ROVER_STREAM_SOURCES"],
            "--check",
            "--predictions",
            str(destination),
            "--examples",
            str(examples),
        ],
    )
    s.main()
    with destination.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({(r["split"], r["station"], r["date"]) for r in rows}) == 144
    assert json.loads(examples.read_text(encoding="utf8")) == s.export(dataset, s.evaluate(dataset))
    with pytest.raises(FileExistsError):
        s.main()
