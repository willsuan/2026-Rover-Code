"""Retrospective robustness checks. No saved models or user measurements."""

from __future__ import annotations

import argparse
import json
from csv import DictWriter
from dataclasses import dataclass
from datetime import date
from io import StringIO
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from ..calibration.evaluate import metrics
from ..calibration.pls import response_path
from ..stream_study import study as original
from . import models


SPLITS = (*original.MODES, "new_brook_2024")
SUMMARY = Path(__file__).with_name("summary.json")
REPORT = Path(__file__).with_name("results.csv")
MAIN = ("All", "Arthur", "Nelson")


def folds(data, mode):
    if mode in original.MODES:
        yield from original.folds(data, mode)
        return
    if mode != "new_brook_2024":
        raise ValueError("Unknown test split")
    make_train = data.dates < date(2024, 1, 1)
    make_test = (~make_train) & (data.dates < date(2025, 1, 1))
    for name in ("Arthur", "Nelson"):
        held = data.brooks == name
        yield ~held & make_train, held & make_test


@dataclass(frozen=True)
class Trial:
    mode: str
    samples: original.Readings
    low: np.ndarray
    high: np.ndarray
    estimates: dict[str, np.ndarray]

    def groups(self):
        s = self.samples
        yield "All", np.ones(len(s.doc), dtype=bool)
        for name in MAIN[1:]:
            yield name, s.brooks == name
        for code in ("al", "au"):
            yield code, s.station == code
        yield "UV_low", self.low
        yield "UV_in", ~(self.low | self.high)
        yield "UV_high", self.high
        yield "DOC_below_5", s.doc < 5
        yield "DOC_at_least_5", s.doc >= 5

    def scores(self, mask, model):
        y = self.samples.doc[mask]
        if not len(y):
            raise ValueError("No test observations in this subgroup")
        pred = self.estimates[model][mask]
        changed = 0
        if model in ("floor", "hybrid"):
            changed = int(((self.estimates["pls"][mask] < 0) & (pred == 0)).sum())
        return {
            "n": len(y),
            **metrics(pred - y),
            "negative": int((pred < 0).sum()),
            "floored": changed,
            "differs_from_pls": int((np.abs(self.estimates["pls"][mask] - pred) > 1e-9).sum()),
            "minimum": float(pred.min()),
            "maximum": float(pred.max()),
        }

    def results(self):
        for group, use in self.groups():
            if use.any():
                for model in models.ALL:
                    yield {
                        "split": self.mode,
                        "group": group,
                        "model": model,
                        **self.scores(use, model),
                    }

    def comparison(self):
        """Require improvement in both brooks, without sacrificing pooled errors."""
        gains = []
        failures = []
        for group, mask in self.groups():
            if group not in MAIN:
                continue
            before = self.scores(mask, "floor")
            after = self.scores(mask, "shape")
            if after["rmse"] >= before["rmse"]:
                failures.append(group + " RMSE")
            if group == "All":
                for label in ("mae", "worst_absolute_error"):
                    if after[label] > before[label]:
                        failures.append(label)
                if after["negative"]:
                    failures.append("negative")
        for d in np.unique(self.samples.dates):
            subset = self.samples.dates != d
            gains.append(
                self.scores(subset, "floor")["rmse"] - self.scores(subset, "shape")["rmse"]
            )
        return failures, (min(gains), max(gains))

    def predictions(self):
        for i, y in enumerate(self.samples.doc):
            yield {
                "split": self.mode,
                "station": self.samples.station[i],
                "date": self.samples.dates[i],
                "lab_mg_l": y,
                "uv254_m_inv": self.samples.coefficients[i, models.A],
                "uv_group": "low" if self.low[i] else "high" if self.high[i] else "in",
                **{k: v[i] for k, v in self.estimates.items()},
            }


def evaluate(data, mode):
    n = len(data.doc)
    predictions = {k: np.full(n, np.nan) for k in models.ALL}
    seen = np.zeros(n, dtype=bool)
    low = np.zeros(n, dtype=bool)
    high = np.zeros(n, dtype=bool)
    for fit, test in folds(data, mode):
        if np.any(test & (seen | fit)) or not fit.any() or not test.any():
            raise ValueError("Overlapping or empty fold")
        x, z = data.coefficients[fit], data.coefficients[test]
        values = models.predict(x, data.doc[fit], z)
        low[test], high[test] = models.outside(x, z)
        for key, arr in predictions.items():
            arr[test] = values[key]
        seen |= test
    periods = {
        "new_brook_2025": 2025,
        "same_brooks_2025": 2025,
        "new_brook_all_years": None,
        "new_brook_2024": 2024,
    }
    year = periods[mode]
    if year is None:
        expected = np.ones(n, dtype=bool)
    else:
        expected = np.array([d.year == year for d in data.dates])
    if not np.array_equal(seen, expected):
        raise ValueError("Incomplete evaluation")
    retained = original.Readings(
        data.station[seen], data.dates[seen], data.doc[seen], data.coefficients[seen]
    )
    return Trial(
        mode, retained, low[seen], high[seen], {k: v[seen] for k, v in predictions.items()}
    )


def summary(trials):
    """Compact comparison for the optional browser refit, independent of row predictions."""
    source = json.loads(original.REFERENCE.read_text(encoding="utf8"))
    result = {
        "schema": "hf459-zero-v1",
        **{k: source[k] for k in ("source", "attribution", "license")},
        "splits": {},
    }
    for trial in trials:
        groups = {}
        s = trial.samples
        for group, mask in trial.groups():
            if group not in MAIN:
                continue
            fits = {}
            for key in ("pls", "post_zero"):
                pred = trial.estimates[key]
                i = np.flatnonzero(mask)[np.argmax(np.abs(pred[mask] - s.doc[mask]))]
                score = trial.scores(mask, key)
                fits["pls2" if key == "pls" else key] = {
                    **{
                        k: round(score[k], 6)
                        for k in ("mae", "rmse", "bias", "worst_absolute_error")
                    },
                    "negative_estimates": score["negative"],
                    "worst": {
                        "station": str(s.station[i]),
                        "date": s.dates[i].isoformat(),
                        "lab": round(float(s.doc[i]), 6),
                        "predicted": round(float(pred[i]), 6),
                    },
                }
            groups[group] = {"n": int(mask.sum()), "models": fits}
        result["splits"][trial.mode] = {"results": groups}
    return result


def render_csv(rows, precision=None):
    rows = list(rows)
    out = StringIO(newline="")
    writer = DictWriter(out, fieldnames=tuple(rows[0]), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        if precision is not None:
            r = {k: f"{v:.{precision}f}" if isinstance(v, float) else v for k, v in r.items()}
        writer.writerow(r)
    return out.getvalue()


def boundary_jumps(data):
    """Measure response to a tiny perturbation about each training UV minimum."""
    jumps = {name: 0.0 for name in models.ALL}
    for fit, _ in folds(data, SPLITS[0]):
        x = data.coefficients[fit]
        a = x[:, models.A]
        rays = x * (a.min() / a[:, None])
        z = np.vstack([rays * (1 - 1e-6), rays * (1 + 1e-6)])
        for name, v in models.predict(x, data.doc[fit], z).items():
            below, above = np.split(v, 2)
            jumps[name] = max(jumps[name], float(np.abs(below - above).max()))
    return jumps


def benchmark(data, rounds=100):
    arrays = [
        (data.coefficients[f], data.doc[f], data.coefficients[t]) for f, t in folds(data, SPLITS[0])
    ]
    methods = {
        "PLS": lambda x, y, z: response_path(x, y, z, 2)[0][:, -1],
        "positive line": lambda x, y, z: models.positive_line(x[:, models.A], y, z[:, models.A]),
        "shape": models.shape,
        "zero intercept": models.zero_intercept,
        "all models": models.predict,
    }
    for name, fn in methods.items():
        times = []
        for i in range(rounds + 5):
            start = perf_counter_ns()
            for x, y, z in arrays:
                fn(x, y, z)
            elapsed = (perf_counter_ns() - start) / 1e6
            if i >= 5:
                times.append(elapsed)
        p50, p95 = np.percentile(times, [50, 95])
        print(f"{name} for both folds, {rounds} iterations, median {p50:.3f} ms, p95 {p95:.3f} ms")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument(
        "--summary", action="store_true", help="Print only browser verification scores"
    )
    cli.add_argument("--check", action="store_true", help="Verify scores against results.csv")
    cli.add_argument("--predictions", type=Path, help="Write held-out values to a new CSV")
    cli.add_argument("--benchmark", action="store_true", help="Time fits on preloaded arrays")
    options = cli.parse_args()
    data = original.read(options.directory)
    trials = [evaluate(data, mode) for mode in SPLITS]
    csv = render_csv((row for t in trials for row in t.results()), 6)
    report = summary(trials)
    if options.check:
        if report != json.loads(SUMMARY.read_text(encoding="utf8")):
            raise ValueError("Browser comparison does not match")
        if csv != REPORT.read_text(encoding="utf8"):
            raise ValueError("Published follow-up does not match")
        print(
            "Largest boundary jumps in mg/L",
            {k: round(v, 7) for k, v in boundary_jumps(data).items()},
        )
        for trial in trials:
            failures, (low, high) = trial.comparison()
            print(
                f"{trial.mode} · unmet criteria {failures} · date omission RMSE gain range {low:.3f} to {high:.3f} mg/L"
            )
    elif options.summary:
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(csv, end="")
    if options.predictions:
        with options.predictions.open("x", encoding="utf8", newline="") as out:
            out.write(render_csv(p for t in trials for p in t.predictions()))
    if options.benchmark:
        benchmark(data)


if __name__ == "__main__":
    main()
