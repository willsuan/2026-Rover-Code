"""Evaluate one spectral regressor under two distinct geographic holdouts."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

if __package__:
    from .read_soil import Samples, read
else:
    from read_soil import Samples, read


# Largest first. Prefer stronger shrinkage on exact ties.
PENALTIES = 10.0 ** np.arange(0, -9, -1)
WINDOWS = {"visible": (420, 780), "full": (350, 2500)}


def locations(field, point, folds):
    """Balance samples within field, never splitting a Field + Point pair."""
    if len(field) != len(point) or folds < 2:
        raise ValueError("invalid grouping request")
    assignment = np.full(len(field), -1, dtype=int)
    global_count = np.zeros(folds, dtype=int)
    for name in np.unique(field):
        counts = Counter(point[field == name])
        if len(counts) < folds:
            raise ValueError("too few locations in field")
        local_count = np.zeros(folds, dtype=int)
        for key, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            fold = min(range(folds), key=lambda i: (local_count[i], global_count[i], i))
            assignment[(field == name) & (point == key)] = fold
            local_count[fold] += count
            global_count[fold] += count
    if np.any(assignment < 0):
        raise ValueError("incomplete fold assignment")
    return assignment


def outer(field, point, split):
    if split == "field":
        return np.unique(field, return_inverse=True)[1]
    if split == "location":
        return locations(field, point, 6)
    raise ValueError("unknown split")


def ridge_path(train, carbon, test, penalties):
    """Train-centered linear ridge, regularized relative to training scatter."""
    mean = train.mean(axis=0)
    ybar = carbon.mean()
    centered = train - mean
    gram = centered @ centered.T
    energy = np.trace(gram)
    if not np.isfinite(energy) or energy <= 0:
        raise ValueError("training spectra have no usable variation")
    values, vectors = np.linalg.eigh(gram)
    # Tiny negative eigenvalues can occur in roundoff on collinear channels.
    denom = np.maximum(values[:, None], 0.0) + energy * penalties[None, :]
    target = vectors.T @ (carbon - ybar)
    coefficients = centered.T @ (vectors @ (target[:, None] / denom))
    return (test - mean) @ coefficients + ybar


def choose_penalty(train, carbon, field, point):
    """All selection stays inside each training partition, for both protocols."""
    groups = locations(field, point, 5)
    errors = np.zeros(len(PENALTIES))
    for fold in np.unique(groups):
        valid = groups == fold
        predictions = ridge_path(train[~valid], carbon[~valid], train[valid], PENALTIES)
        errors += np.sum((predictions - carbon[valid, None]) ** 2, axis=0)
    return float(PENALTIES[np.argmin(errors)])


def metrics(truth, predicted, field, point):
    if not (len(truth) == len(predicted) == len(field) == len(point) > 0):
        raise ValueError("metric inputs must align")
    if not np.isfinite(truth).all() or not np.isfinite(predicted).all():
        raise ValueError("invalid target or prediction")
    errors = predicted - truth
    variation = np.sum((truth - truth.mean()) ** 2)
    return dict(
        n=len(truth),
        points=len(set(zip(field, point))),
        rmse=round(float(np.sqrt(np.mean(errors**2))), 6),
        bias=round(float(np.mean(errors)), 6),
        mae=round(float(np.mean(np.abs(errors))), 6),
        r2=round(float(1 - np.sum(errors**2) / variation), 6) if variation else None,
    )


def validate(samples):
    x, y, nm = samples.reflectance, samples.carbon, samples.wavelength
    if (
        y.ndim != 1
        or samples.field.shape != y.shape
        or samples.point.shape != y.shape
        or nm.ndim != 1
        or x.shape != (len(y), len(nm))
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or not np.all(np.diff(nm) > 0)
        or len(np.unique(samples.field)) != 6
    ):
        raise ValueError("expected aligned finite spectra across six fields")


def evaluate(samples: Samples):
    validate(samples)
    field, point, y = samples.field, samples.point, samples.carbon
    fields = np.unique(field).tolist()
    results, audit = [], []
    for split in ("location", "field"):
        groups = outer(field, point, split)
        for window, (low, high) in {"none": (0, 0), **WINDOWS}.items():
            mask = (samples.wavelength >= low) & (samples.wavelength <= high)
            x = samples.reflectance[:, mask]
            predictions = np.full(len(y), np.nan)
            for fold in np.unique(groups):
                test = groups == fold
                train = ~test
                if window == "none":
                    predictions[test] = y[train].mean()
                    continue
                alpha = choose_penalty(x[train], y[train], field[train], point[train])
                predictions[test] = ridge_path(x[train], y[train], x[test], np.array([alpha]))[:, 0]
                audit.append(
                    dict(
                        split=split,
                        window=window,
                        fold=int(fold) + 1,
                        fields=np.unique(field[test]).tolist(),
                        test_n=int(test.sum()),
                        train_n=int(train.sum()),
                        penalty=float(f"{alpha:.1g}"),
                    )
                )

            def score(selected):
                return metrics(y[selected], predictions[selected], field[selected], point[selected])

            results.append(
                dict(
                    split=split,
                    window=window,
                    model="mean" if window == "none" else "ridge",
                    overall=score(slice(None)),
                    fields={key: score(field == key) for key in fields},
                )
            )
    return dict(
        schema="soil-transfer-v1",
        source="https://doi.org/10.5281/zenodo.10691695",
        attribution="Simon Oberholzer (2024), v1.0, with Laura Summerauer",
        license="https://creativecommons.org/licenses/by/4.0/",
        changes="Grouped regression on mean laboratory reflectance. Aggregate test scores.",
        target="Corg",
        units="g/kg",
        bias="prediction minus reference",
        n=len(y),
        points=len(set(zip(field, point))),
        fields=fields,
        windows_nm=WINDOWS,
        results=results,
        folds=audit,
    )


def render(summary):
    return json.dumps(summary, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Original Zenodo_upload.zip")
    parser.add_argument("--check", action="store_true", help="compare with summary.json")
    args = parser.parse_args()
    result = render(evaluate(read(args.archive)))
    if args.check:
        if result != Path(__file__).with_name("summary.json").read_text(encoding="utf-8"):
            parser.exit(1, "Evaluation differs from the saved summary.\n")
        print("All grouped metrics and fold selections match.")
    else:
        print(result, end="")
