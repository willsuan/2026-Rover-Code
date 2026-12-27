"""Frozen HF459 regressions applied to independent BCO-DMO coastal data."""

from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path

import numpy as np

from ..calibration.evaluate import metrics
from ..calibration.pls import response_path
from ..stream_followup.models import A, zero_intercept
from ..stream_followup.study import render_csv
from ..stream_study import study as forest
from . import archive

REFERENCE = Path(__file__).with_name("summary.json")
MODELS = ("mean", "uv254", "pls2", "post_zero")


def training(data):
    selected = data.dates < date(2025, 1, 1)
    if selected.sum() != 72 or any(
        (data.station[selected] == k).sum() != 24 for k in forest.STATIONS
    ):
        raise ValueError("Expected 72 pre-2025 training records")
    return data.coefficients[selected], data.doc[selected]


def forecast(x, y, z):
    """The test matrix is entirely optical. No external targets enter the fit."""
    if x.shape != (72, 451) or y.shape != (72,) or z.ndim != 2 or z.shape[1] != 451:
        raise ValueError("Expected the same 451-band grid for both archives")
    if not all(np.isfinite(a).all() for a in (x, y, z)):
        raise ValueError("Input must be finite")
    a = x[:, A]
    centered = a - a.mean()
    slope = (centered @ (y - y.mean())) / (centered @ centered)
    predictions = {
        "mean": np.full(len(z), y.mean()),
        "uv254": y.mean() + slope * (z[:, A] - a.mean()),
        "pls2": response_path(x, y, z, 2)[0][:, -1],
        "post_zero": zero_intercept(x, y, z),
    }
    if not all(np.isfinite(v).all() for v in predictions.values()):
        raise ValueError("Non-finite estimate")
    return predictions


def range_counts(values, train):
    below = int((values < train.min()).sum())
    above = int((values > train.max()).sum())
    return {"below": below, "inside": len(values) - below - above, "above": above}


def observed_range(values):
    return [round(float(f(values)), 6) for f in (np.min, np.max)]


def masks(data):
    valid = np.isfinite(data.doc)
    yield "All", valid
    for name in archive.CAMPAIGNS:
        yield name, valid & (data.campaign == name)
    s = data.salinity
    yield "salinity_below_1", valid & (s < 1)
    yield "salinity_1_to_below_30", valid & (s >= 1) & (s < 30)
    yield "salinity_30_and_over", valid & (s >= 30)
    yield "unknown_salinity", valid & ~np.isfinite(s)


def describe(data, mask, output, x, y):
    lab = data.doc[mask]
    if not len(lab):
        return {"n": 0}
    uv = data.curves[mask, A]
    group = {
        "n": len(lab),
        "dates": len(np.unique(data.dates[mask])),
        "uv254_range": observed_range(uv),
        "lab_range": observed_range(lab),
        "uv254_vs_training": range_counts(uv, x[:, A]),
        "lab_vs_training": range_counts(lab, y),
        "models": {},
    }
    denom = np.sum((lab - lab.mean()) ** 2)
    for name, pred in output.items():
        error = pred[mask] - lab
        i = np.flatnonzero(mask)[np.argmax(np.abs(error))]
        group["models"][name] = {
            **{k: round(v, 6) for k, v in metrics(error).items()},
            "r2": round(float(1 - (error @ error) / denom), 6) if denom > 0 else None,
            "negative_estimates": int((pred[mask] < 0).sum()),
            "prediction_range": observed_range(pred[mask]),
            "worst": {
                "campaign": str(data.campaign[i]),
                "date": str(data.dates[i]),
                "station": str(data.station[i]),
                "lab": round(float(data.doc[i]), 6),
                "predicted": round(float(pred[i]), 6),
            },
        }
    return group


def checks(groups):
    fail = []
    for name in ("All", *archive.CAMPAIGNS):
        models = groups[name]["models"]
        if models["post_zero"]["rmse"] >= models["pls2"]["rmse"]:
            fail.append(name + " RMSE")
    models = groups["All"]["models"]
    for metric in ("mae", "worst_absolute_error"):
        if models["post_zero"][metric] > models["pls2"][metric]:
            fail.append(metric)
    if models["post_zero"]["negative_estimates"]:
        fail.append("negative")
    return fail


def sensitivity(data, output):
    valid = np.isfinite(data.doc)

    def mse(mask, k):
        return float(np.mean(np.square(output[k][mask] - data.doc[mask])))

    dates = np.unique(data.dates[valid])
    gains = []
    for d in dates:
        subset = valid & (data.dates != d)
        gains.append(np.sqrt(mse(subset, "pls2")) - np.sqrt(mse(subset, "post_zero")))
    return {
        "omitted_dates": len(gains),
        "rmse_gain_range_omitting_one_date": observed_range(gains),
        "equal_campaign_rmse": {
            k: round(
                float(
                    np.sqrt(
                        np.mean([mse(valid & (data.campaign == c), k) for c in archive.CAMPAIGNS])
                    )
                ),
                6,
            )
            for k in MODELS
        },
    }


def evaluate(forest_data, data):
    x, y = training(forest_data)
    output = forecast(x, y, data.curves)
    groups = {name: describe(data, mask, output, x, y) for name, mask in masks(data)}
    report = {
        "schema": "hf459-coastal-transfer-v1",
        "training": {
            "source": "https://doi.org/10.6073/pasta/8c70d34ad58a58021dea56acf49e8523",
            "n": len(x),
            "uv254_range": observed_range(x[:, A]),
            "lab_range": observed_range(y),
        },
        "external": {
            "source": archive.SOURCE,
            "credit": "Osburn et al. (2011), BCO-DMO 3296",
            "license": "https://creativecommons.org/licenses/by/4.0/",
            "sha256": archive.SHA256,
            "n": len(data.curves),
            "missing_doc": int(np.isnan(data.doc).sum()),
            "processing": {
                c: archive.processing_check(data.curves[data.campaign == c])
                for c in archive.CAMPAIGNS
            },
        },
        "units": {"carbon": "mg C/L", "optics": "Napierian m^-1"},
        "groups": groups,
        "unmet_criteria": checks(groups),
        **sensitivity(data, output),
    }
    return report, output


def predictions(data, output):
    """Write only paired cases, preserving any physically invalid predictions."""
    for i in np.flatnonzero(np.isfinite(data.doc)):
        yield {
            "campaign": data.campaign[i],
            "station": data.station[i],
            "date": data.dates[i],
            "salinity": "" if not np.isfinite(data.salinity[i]) else data.salinity[i],
            "uv254_m_inv": data.curves[i, A],
            "lab_mg_l": data.doc[i],
            **{k: vals[i] for k, vals in output.items()},
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hf459", type=Path)
    parser.add_argument("coastal_csv", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--predictions", type=Path, help="Optional new CSV of paired outcomes")
    args = parser.parse_args()
    data = archive.read(args.coastal_csv)
    report, output = evaluate(forest.read(args.hf459), data)
    if args.check:
        if report != json.loads(REFERENCE.read_text(encoding="utf8")):
            raise ValueError("External results disagree with the verified summary")
        print(
            "Verified 72 training records and 234 independent archive pairs across two campaigns."
        )
    else:
        print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
    if args.predictions:
        with args.predictions.open("x", encoding="utf8", newline="") as out:
            out.write(render_csv(predictions(data, output)))


if __name__ == "__main__":
    main()
