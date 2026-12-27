"""Nested, whole-field validation of regressors for the Swiss reflectance study."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..soil_study.read_soil import RELEASE, Samples, read
from ..soil_study.transfer import metrics, outer, render, validate
from .models import FAMILIES, SETTINGS, paths


WINDOWS = {"visible": (420, 780), "short": (350, 1000), "full": (350, 2500)}


def select(x, y, field):
    """Choose settings by summed squared error over five inner field holdouts."""
    fields = np.unique(field)
    if len(fields) != 5:
        raise ValueError("expected five development fields")
    losses = {name: np.zeros(len(grid)) for name, grid in SETTINGS.items()}
    for key in fields:
        val = field == key
        candidates = paths(x[~val], y[~val], x[val])
        for name, estimates in candidates.items():
            losses[name] += np.sum((estimates - y[val, None]) ** 2, axis=0)
    indices = {name: int(np.argmin(values)) for name, values in losses.items()}
    winner = min(FAMILIES, key=lambda name: losses[name][indices[name]])
    choices = {
        name: {
            **SETTINGS[name][i],
            "inner_rmse": round(float(np.sqrt(losses[name][i] / len(y))), 6),
        }
        for name, i in indices.items()
    }
    return indices, choices, winner


def predict_fold(x, y, field, query):
    """The held field contributes only its query spectra."""
    indices, choices, winner = select(x, y, field)
    fitted = paths(x, y, query)
    predictions = {name: fitted[name][:, i] for name, i in indices.items()}
    predictions["inner_choice"] = predictions[winner]
    return predictions, choices, winner


def score(window, model, y, prediction, field, point):
    by_field = {}
    rmse = []
    for key in np.unique(field).tolist():
        group = field == key
        by_field[key] = metrics(y[group], prediction[group], field[group], point[group])
        rmse.append(float(np.sqrt(np.mean((y[group] - prediction[group]) ** 2))))
    return dict(
        split="field",
        window=window,
        model=model,
        overall=metrics(y, prediction, field, point),
        fields=by_field,
        mean_field_rmse=round(float(np.mean(rmse)), 6),
        worst_field_rmse=round(max(rmse), 6),
    )


def evaluate(samples: Samples):
    validate(samples)
    field, point, y = samples.field, samples.point, samples.carbon
    groups = outer(field, point, "field")
    audit, results = [], []
    for window, (low, high) in WINDOWS.items():
        use = (samples.wavelength >= low) & (samples.wavelength <= high)
        if not use.any():
            raise ValueError(f"missing wavelengths for {window}")
        x = samples.reflectance[:, use]
        held = {name: np.full(len(y), np.nan) for name in (*SETTINGS, "inner_choice")}
        for fold in np.unique(groups):
            test = groups == fold
            train = ~test
            pred, settings, winner = predict_fold(x[train], y[train], field[train], x[test])
            for name, values in pred.items():
                held[name][test] = values
            audit.append(
                dict(
                    window=window,
                    field=str(field[test][0]),
                    train_n=int(train.sum()),
                    test_n=int(test.sum()),
                    settings=settings,
                    inner_choice=winner,
                )
            )
        for name, values in held.items():
            results.append(score(window, name, y, values, field, point))
    return dict(
        schema="soil-models-v1",
        source="https://doi.org/10.5281/zenodo.10691695",
        source_sha256=RELEASE,
        attribution="Simon Oberholzer (2024), v1.0, with Laura Summerauer",
        license="https://creativecommons.org/licenses/by/4.0/",
        changes="Nested whole-field comparisons of laboratory reflectance regressions.",
        status="Exploratory reanalysis of previously scored fields",
        target="Corg",
        units="g/kg",
        bias="prediction minus reference",
        n=len(y),
        points=len(set(zip(field, point))),
        fields=np.unique(field).tolist(),
        windows_nm=WINDOWS,
        primary="visible",
        results=results,
        folds=audit,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Original Zenodo_upload.zip")
    parser.add_argument("--check", action="store_true", help="compare against summary.json")
    args = parser.parse_args()
    report = render(evaluate(read(args.archive)))
    if args.check:
        if report != Path(__file__).with_name("summary.json").read_text(encoding="utf-8"):
            parser.exit(1, "Results differ from the saved summary.\n")
        print("All 21 comparisons and 18 outer-fold selections match.")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
