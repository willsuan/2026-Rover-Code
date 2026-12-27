"""Reproduce the inorganic absorbance study without a device or network."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from .export_fit import frozen
    from .models import predict, select, single_basis, unmix
else:
    from export_fit import frozen
    from models import predict, select, single_basis, unmix


SHA256 = "7cb55f7fe280e73da8ce2ade2b986899f5e620d9a59dd781c4fbf71b79adf347"
SOURCE = "https://chem.libretexts.org/Ancillary_Materials/Worksheets/Worksheets%3A_Analytical_Chemistry_II/Spectral_Data_Set_with_Suggested_Uses"
CHANNELS = ["Cu", "Co", "Cr", "Ni"]
CITATION = "David Harvey, Spectral Data Set with Suggested Uses, ASDL / Chemistry LibreTexts, PITTCON 2018."
LICENSE = "https://creativecommons.org/licenses/by-nc-sa/4.0/"


def load(path):
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Expected the original revision 1 teaching workbook. See README.")
    from openpyxl import load_workbook

    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = list(book["allSpec"].values)
    finally:
        book.close()
    if len(rows) != 81 or any(len(r) != 642 for r in rows):
        raise ValueError("incorrect dimensions")
    if list(rows[0][:7]) != ["sample", "analytes", "dimensions"] + ["conc" + k for k in CHANNELS]:
        raise ValueError("unexpected header")
    nm = np.array(rows[0][7:], dtype=float)
    x = np.array([r[7:] for r in rows[1:]], dtype=float)
    targets = np.array([r[3:7] for r in rows[1:]], dtype=float)
    if (
        not np.isfinite(nm).all()
        or not np.isfinite(x).all()
        or not np.isfinite(targets).all()
        or not np.all(np.diff(nm) > 0)
        or np.any(targets < 0)
        or len(set(r[0] for r in rows[1:])) != len(x)
        or len(np.unique(x, axis=0)) != len(x)
    ):
        raise ValueError("invalid or duplicate measurement")
    for row, values in zip(rows[1:], targets):
        if row[2] != (values > 0).sum() or any(
            (metal in row[1]) != (v > 0) for metal, v in zip(CHANNELS, values)
        ):
            raise ValueError("inconsistent labels")
    count = (targets > 0).sum(axis=1)
    if np.bincount(count).tolist() != [0, 20, 30, 24, 6]:
        raise ValueError("mismatched target groups")
    scales = targets[count == 1].max(axis=0)
    return nm, x, targets / scales, scales


def assess(actual, predicted):
    delta = np.abs(predicted - actual) * 100
    out = {
        "rows": len(actual),
        "mae_pct_scale": float(delta.mean()),
        "mae_by_component": delta.mean(axis=0).tolist(),
        "worst_cell_pct_scale": float(delta.max()),
        "presence": {},
    }
    for cutoff in (0.025, 0.05, 0.10):
        calls, truth = predicted >= cutoff, actual > 0
        out["presence"][str(cutoff)] = {
            "exact": int((calls == truth).all(axis=1).sum()),
            "missed": int((~calls & truth).sum()),
            "spurious": int((calls & ~truth).sum()),
        }
    return out


def shifted(nm, values):
    return np.stack([np.interp(nm + 4, nm, row) for row in values])


def faults(nm, values):
    return {
        "observed": values,
        "background": values + 0.012 + 0.010 * np.linspace(-1, 1, len(nm)),
        "shift": shifted(nm, values),
    }


def missing_component(x, y):
    # Keep mixture size constant between the known and outside-library groups.
    counts = (y > 0).sum(axis=1)
    test = counts == 3
    checks = {}
    for j, label in enumerate(CHANNELS):
        allowed = (counts <= 2) & (y[:, j] == 0)
        basis = single_basis(x[allowed], np.delete(y[allowed], j, axis=1))
        _, err = unmix(basis, x)
        score = err / np.maximum(np.linalg.norm(x, axis=1), 1e-12)
        limit = float(np.quantile(score[allowed], 0.95))
        unknown = test & (y[:, j] > 0)
        known = test & (y[:, j] == 0)
        checks[label] = {
            "threshold": limit,
            "library_rows": int(allowed.sum()),
            "refused_unknown": int((score[unknown] > limit).sum()),
            "unknown": int(unknown.sum()),
            "refused_known": int((score[known] > limit).sum()),
            "known": int(known.sum()),
        }
    return checks


def evaluate(nm, all_x, all_y):
    count = (all_y > 0).sum(axis=1)
    fit = count <= 2
    x, y = all_x[fit], all_y[fit]
    query, truth = all_x[~fit], all_y[~fit]
    winner, families, scores = select(nm, x, y)
    variants = faults(nm, query)
    configs, replay = {}, {}
    for name, config in families.items():
        estimates = {key: predict(config, nm, x, y, data) for key, data in variants.items()}
        configs[name] = {
            "variant": config._asdict(),
            "dev_mae_pct_scale": scores[config] * 100,
            "tests": {k: assess(truth, z) for k, z in estimates.items()},
            "observed_by_size": {
                str(i): assess(truth[t], estimates["observed"][t])
                for i in (3, 4)
                for t in [count[~fit] == i]
            },
        }
        replay[name] = estimates
    result = {
        "nm": [float(nm[0]), float(nm[-1])],
        "channels": len(nm),
        "selected": winner.method,
        "methods": configs,
        "missing_component": missing_component(all_x, all_y),
    }
    examples = []
    for i, ix in enumerate(np.flatnonzero(~fit)):
        examples.append(
            {
                "id": f"row-{ix + 2:02d}",
                "actual": truth[i].tolist(),
                "absorbance": query[i].tolist(),
                "predictions": {
                    name: {k: row[i].round(8).tolist() for k, row in pred.items()}
                    for name, pred in replay.items()
                },
            }
        )
    return result, {"axis": nm.tolist(), "cases": examples, **frozen(nm, x, y, families)}


def run(path):
    nm, x, y, scales = load(path)
    meta = {
        "citation": CITATION,
        "url": SOURCE,
        "license": LICENSE,
        "source_sha256": SHA256,
        "components": CHANNELS,
        "scale_molar": scales.tolist(),
        "development": 50,
        "challenge": 30,
    }
    report, demo = dict(meta), dict(meta)
    for name, mask in [("full", nm > 0), ("visible", (nm >= 420) & (nm <= 780))]:
        result, examples = evaluate(nm[mask], x[:, mask], y)
        report[name] = result
        demo[name] = {"report": result, **examples}
    return report, {"format": "harvey-absorbance-1", **demo}


def clean(obj):
    if isinstance(obj, float):
        return round(obj, 9)
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean(v) for v in obj]
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--examples", type=Path, help="Optional local, attributed teaching examples"
    )
    args = parser.parse_args()
    if args.report and args.examples and args.report.resolve() == args.examples.resolve():
        parser.error("report and examples need different paths")
    if args.workbook.resolve() in [p.resolve() for p in (args.report, args.examples) if p]:
        parser.error("cannot overwrite the workbook")
    report, demo = run(args.workbook)
    if args.report:
        args.report.write_text(
            json.dumps(clean(report), indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
    if args.examples:
        args.examples.write_text(
            json.dumps(demo, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf8"
        )
    for window in ("full", "visible"):
        print(window, "development choice", report[window]["selected"])
        for name, row in report[window]["methods"].items():
            results = row["tests"]
            errors = [round(r["mae_pct_scale"], 3) for r in results.values()]
            print(
                name,
                row["variant"],
                round(row["dev_mae_pct_scale"], 3),
                errors,
                results["observed"]["presence"]["0.05"],
            )
        print(report[window]["missing_component"])


if __name__ == "__main__":
    main()
