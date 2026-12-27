"""Compare ultraviolet and visible channels in the open Harvard Forest HF459 v1 release."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import numpy as np

from ..calibration.evaluate import estimate, metrics
from ..soil_models.models import SETTINGS, kernel_path
from ..calibration.pls import response_path

FILES = {
    "hf459-07-al-doc-w.csv": "281646e2301a5f3bd0ff51d1779d7716474c361e3a85bffa005a55b14fcc7c16",
    "hf459-08-al-cdom-w.csv": "48d4a1c3322666b880941c3b1fac053ce8c8c82bbcbaad20ea03957e88308488",
    "hf459-11-au-doc-w.csv": "dc6861dca8c76dcdc6f83a0ba51f039462c84c115dd113ed171b42f8ee640c5c",
    "hf459-12-au-cdom-w.csv": "b74d6e68d9a731104f19e53df299a3354e74dc4d0be56774438c68bedf173d7c",
    "hf459-14-nb-doc-w.csv": "ddbb91035df9d7429b1f96da9b34a8206a7505039d0173c6efdea1a229e0bd91",
    "hf459-15-nb-cdom-w.csv": "092c09fd3425268e80d0507061b211d246cab5a08ec5c09c65cfce3ab9099a52",
}
STATIONS = {"al": "Arthur", "au": "Arthur", "nb": "Nelson"}
WAVES = np.arange(250, 701)
MODES = ("new_brook_2025", "same_brooks_2025", "new_brook_all_years")
REFERENCE = Path(__file__).with_name("summary.json")


@dataclass(frozen=True)
class Readings:
    station: np.ndarray
    dates: np.ndarray
    doc: np.ndarray
    coefficients: np.ndarray

    @property
    def brooks(self):
        return np.array([STATIONS[s] for s in self.station])


def rows(path):
    content = path.read_bytes()
    if sha256(content).hexdigest() != FILES[path.name]:
        raise ValueError(f"Expected original HF459 v1 file {path.name}")
    return list(csv.DictReader(StringIO(content.decode("utf8"))))


def station_pairs(labels, optical):
    """Match lab and date inside one station. Never use a DOC-only visit."""
    chosen = {}
    for row in labels:
        if row["lab"] != "Fichot":
            continue
        key = date.fromisoformat(row["date"])
        if key in chosen:
            raise ValueError("Ambiguous Fichot measurement")
        chosen[key] = float(row["DOC"]) * 0.012011
    matched = {}
    for row in optical:
        key = date.fromisoformat(row["date"])
        if key in matched or key not in chosen:
            raise ValueError("Missing lab result or repeated spectrum")
        x = np.array([float(row[f"ag_{i}"]) for i in WAVES])
        y = chosen[key]
        if not (np.isfinite(x).all() and np.isfinite(y) and y >= 0):
            raise ValueError("Invalid measurement")
        matched[key] = (y, x)
    return matched


def read(directory):
    observations = []
    common = None
    for station in STATIONS:
        pair = [rows(directory / name) for name in FILES if f"-{station}-" in name]
        analyses = station_pairs(*pair)
        if len(analyses) != 32 or (common is not None and common != analyses.keys()):
            raise ValueError("Expected all stations on the same 32 dates")
        common = set(analyses)
        observations.extend((station, d, *analyses[d]) for d in sorted(analyses))
    return Readings(*(np.asarray(part) for part in zip(*observations)))


def folds(samples, mode):
    """Each prediction has its own training mask. Discard all forbidden rows."""
    if mode not in MODES:
        raise ValueError("Unknown split")
    later = samples.dates >= date(2025, 1, 1)
    brooks = samples.brooks
    if mode == "same_brooks_2025":
        yield ~later, later
        return
    for name in sorted(set(brooks)):
        test = brooks == name
        if mode == "new_brook_2025":
            yield ~test & ~later, test & later
        else:
            yield ~test, test


def predict(x, y, z):
    """Each model consumes only training labels and optical inputs."""
    base, _ = estimate(x, y, z, 254 - 250)
    visible = WAVES >= 420
    vis, _ = estimate(x[:, visible], y, z[:, visible], 0)
    columns = np.isin(WAVES, [254, 365])

    def design(spectra):
        return np.column_stack([np.ones(len(spectra)), spectra[:, columns]])

    dual = design(z) @ np.linalg.lstsq(design(x), y, rcond=None)[0]
    gaussian = SETTINGS["rbf"].index({"b": 1.0, "penalty": 0.001})
    planned = {
        "mean": base["mean"],
        "uv254": base["single_band"],
        "visible420": vis["single_band"],
        "two_band": dual,
        "visible_ridge": vis["ridge"],
        "ridge": base["ridge"],
        "pls2": base["pls2"],
        "gaussian": kernel_path(x, y, z)[:, gaussian],
    }

    # Exploratory only. Added after seeing results for the original eight models.
    for start in (280, 300, 350, 420):
        keep = WAVES >= start
        path, _ = response_path(x[:, keep], y, z[:, keep], 2)
        planned[f"pls_from_{start}"] = path[:, 1]
    return planned


def score(samples, mode):
    assigned = np.zeros(len(samples.doc), dtype=bool)
    estimates = {}
    sizes = []
    for train, test in folds(samples, mode):
        if np.any(test & (assigned | train)) or not train.any() or not test.any():
            raise ValueError("Invalid partition")
        sizes.append([int(train.sum()), int(test.sum())])
        fits = predict(samples.coefficients[train], samples.doc[train], samples.coefficients[test])
        for model, values in fits.items():
            estimates.setdefault(model, np.full(len(samples.doc), np.nan))[test] = values
        assigned |= test
    expected = (
        samples.dates >= date(2025, 1, 1)
        if mode != "new_brook_all_years"
        else np.ones_like(assigned)
    )
    if not np.array_equal(assigned, expected):
        raise ValueError("Incomplete holdout")
    report = {}
    for name in ("All", "Arthur", "Nelson"):
        selected = assigned if name == "All" else assigned & (samples.brooks == name)
        subset = np.flatnonzero(selected)
        group = {}
        for key, pred in estimates.items():
            error = pred[selected] - samples.doc[selected]
            if not np.isfinite(error).all():
                raise ValueError("Non-finite prediction")
            i = subset[np.argmax(np.abs(error))]
            actual, forecast = samples.doc[i], pred[i]
            group[key] = {
                **{k: round(v, 6) for k, v in metrics(error).items()},
                "negative_estimates": int((pred[selected] < 0).sum()),
                "worst": {
                    "station": str(samples.station[i]),
                    "date": samples.dates[i].isoformat(),
                    "lab": round(float(actual), 6),
                    "predicted": round(float(forecast), 6),
                },
            }
        report[name] = {"n": len(subset), "models": group}
    return {"train_test_sizes": sizes, "results": report}, estimates


def evaluate(samples):
    return {
        "schema": "hf459-transfer-v1",
        "source": "https://doi.org/10.6073/pasta/8c70d34ad58a58021dea56acf49e8523",
        "attribution": "Fichot, Whittington, Hong, Kaiser & Ghosh (2026) · HF459 v1",
        "license": "https://creativecommons.org/publicdomain/zero/1.0/",
        "splits": {mode: score(samples, mode)[0] for mode in MODES},
    }


def export(samples, report):
    return {
        "format": "hf459-readings-1",
        "source": report["source"],
        "attribution": report["attribution"],
        "license": report["license"],
        "axis_nm": WAVES.tolist(),
        "units": {"lab": "mg C/L", "values": "Napierian m^-1"},
        "rows": [
            {"station": str(s), "date": d.isoformat(), "lab": float(y), "values": x.tolist()}
            for s, d, y, x in zip(samples.station, samples.dates, samples.doc, samples.coefficients)
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument(
        "--predictions", type=Path, help="Write one row per tested observation and split"
    )
    p.add_argument("--examples", type=Path, help="Export original observations without estimates")
    args = p.parse_args()
    data = read(args.directory)
    summary = evaluate(data)
    if args.check:
        if json.loads(REFERENCE.read_text(encoding="utf8")) != summary:
            raise ValueError("HF459 results differ from the checked summary")
        print("Verified 96 spectra, two brooks and three complete comparisons.")
    else:
        print(json.dumps(summary, indent=2, allow_nan=False, ensure_ascii=False))
    if args.examples:
        with args.examples.open("x", encoding="utf8") as out:
            json.dump(export(data, summary), out, allow_nan=False, separators=(",", ":"))
            out.write("\n")
    if args.predictions:
        with args.predictions.open("x", newline="", encoding="utf8") as out:
            writer = csv.writer(out)
            for m, mode in enumerate(MODES):
                _, forecasts = score(data, mode)
                if m == 0:
                    writer.writerow(["split", "station", "date", "doc_mg_l", *forecasts])
                for i in np.flatnonzero(np.isfinite(forecasts["mean"])):
                    writer.writerow(
                        [
                            mode,
                            data.station[i],
                            data.dates[i],
                            data.doc[i],
                            *(v[i] for v in forecasts.values()),
                        ]
                    )


if __name__ == "__main__":
    main()
