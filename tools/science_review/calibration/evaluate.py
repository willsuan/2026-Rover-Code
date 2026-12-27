"""Offline grouped evaluation for lab-reported dissolved organic carbon in water."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import subprocess

import numpy as np

if __package__:
    from .pls import checked_dot, response_path
else:
    from pls import checked_dot, response_path


BRIDGE = Path(__file__).with_name("packets.cjs")
KEY = ("run", "site", "sample_id", "scan_id", "trace_sha256")
HEADER = KEY + (
    "specimen_id",
    "session_id",
    "lab_result_id",
    "matrix",
    "reference_type",
    "doc_mg_l",
)
GROUPS = ("site", "run", "session_id")
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,62}")
NUMBER = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?")
PLACEHOLDERS = {"unknown", "none", "na", "null", "missing", "unset", "tbd", "simulation"}


def packets(paths, selected=None):
    result = subprocess.run(
        ["node", BRIDGE, *paths], input=json.dumps(selected), text=True, capture_output=True
    )
    if result.returncode:
        raise ValueError(result.stderr.strip() or "Cannot validate packets")
    return json.loads(result.stdout)


def labels(data):
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    if tuple(next(reader, [])) != HEADER:
        raise ValueError("Expected the template header with water DOC in mg/L")
    by_hash = {}
    seen = {k: set() for k in ("specimen_id", "lab_result_id", "trace_sha256")}
    for line, values in enumerate(reader, 2):
        if len(values) != len(HEADER):
            raise ValueError(f"Wrong column count at row {line}")
        row = dict(zip(HEADER, values))
        for key in (
            "run",
            "site",
            "sample_id",
            "scan_id",
            "specimen_id",
            "session_id",
            "lab_result_id",
        ):
            value = row[key]
            if not ID.fullmatch(value) or value.endswith(".") or value.lower() in PLACEHOLDERS:
                raise ValueError(f"Missing or invalid {key} at row {line}")
        if not re.fullmatch("[0-9a-f]{64}", row["trace_sha256"]):
            raise ValueError(f"Invalid trace checksum at row {line}")
        for key, used in seen.items():
            value = row[key].lower()
            if value in used:
                raise ValueError(f"Reused {key} at row {line}")
            used.add(value)
        if (row["matrix"], row["reference_type"]) != ("water", "independent_lab"):
            raise ValueError(f"Expected water and independent_lab at row {line}")
        value = row["doc_mg_l"]
        if (
            not NUMBER.fullmatch(value)
            or not math.isfinite(float(value))
            or (float(value) == 0 and re.search("[1-9]", re.split("[eE]", value)[0]))
        ):
            raise ValueError(f"Expected a finite nonnegative lab value in mg/L at row {line}")
        row["doc_mg_l"] = float(value)
        by_hash[row["trace_sha256"]] = row
    if not 1 <= len(by_hash) <= 256:
        raise ValueError("Expected 1–256 independent lab labels")
    return by_hash


def blocks(rows):
    """Connected components prevent even transitive site, run and session overlap."""
    owners = {}
    groups = []
    for i, row in enumerate(rows):
        group = {i}
        keys = [(key, row[key].lower()) for key in GROUPS]
        for key in keys:
            group.update(owners.get(key, ()))
        for j in group:
            for key in GROUPS:
                owners[key, rows[j][key].lower()] = group
    # Each group is encountered once at its smallest index.
    for i, row in enumerate(rows):
        group = owners["site", row["site"].lower()]
        if i == min(group):
            groups.append(sorted(group))
    if len(groups) < 3:
        raise ValueError("Need three independent groups after linking all sites, runs and sessions")
    if any(len(rows) - len(g) < 4 for g in groups):
        raise ValueError("Need at least four training specimens in every holdout")
    return groups


def estimate(train, y, test, band):
    """Fixed comparisons. No held-out labels enter this function."""
    if np.ptp(y) == 0:
        raise ValueError("A training fold has no reference variation")
    mean = y.mean()
    target = y - mean
    scale = train.std(axis=0)
    keep = (np.ptp(train, axis=0) > 0) & (scale > 0)
    baseline = np.full(len(test), mean)
    single, ridge = baseline.copy(), baseline.copy()
    if keep[band]:
        center = train[:, band].mean()
        x = (train[:, band] - center) / scale[band]
        single += (test[:, band] - center) / scale[band] * (x * target).mean()
    if np.any(keep):
        raw = train if keep.all() else train[:, keep]
        query = test if keep.all() else test[:, keep]
        center = raw.mean(axis=0)
        x = raw - center
        z = query - center
        x /= scale[keep]
        z /= scale[keep]
        # Linear kernel per retained channel, with fixed unit ridge penalty.
        gram = checked_dot(x, x.T) / x.shape[1]
        weights = np.linalg.solve(gram + np.eye(len(train)), target)
        ridge += checked_dot(checked_dot(z, x.T) / x.shape[1], weights)
        path, components = response_path(raw, y, query, 2)
        pls = path[:, -1]
    else:
        pls, components = baseline.copy(), 0
    return {"mean": baseline, "single_band": single, "ridge": ridge, "pls2": pls}, {
        "pls_components": components,
        "single_band_constant": not bool(keep[band]),
        "ridge_channels": int(keep.sum()),
    }


def metrics(errors):
    return {
        "mae": float(np.abs(errors).mean()),
        "rmse": float(np.sqrt(np.square(errors).mean())),
        "bias": float(errors.mean()),
        "worst_absolute_error": float(np.abs(errors).max()),
    }


def evaluate(paths, data, band_nm):
    refs = labels(data)
    packet = packets(paths, sorted(refs))
    axis = packet["axis"]
    if len(axis) < 2 or not math.isfinite(band_nm) or band_nm not in axis:
        raise ValueError(
            "Declare an exact measured wavelength on a grid with at least two channels"
        )
    band = axis.index(band_nm)
    rows, vectors = [], []
    for scan in sorted(packet["scans"], key=lambda s: s["trace_sha256"]):
        row = refs[scan["trace_sha256"]]
        if any(row[k] != scan[k] for k in KEY):
            raise ValueError(
                "Label run, site, sample or scan does not match the checksummed packet"
            )
        rows.append(row)
        vectors.append(scan["values"])
    folds = blocks(rows)
    x = np.asarray(vectors, dtype=float)
    y = np.array([r["doc_mg_l"] for r in rows])
    scores, errors = [], {}
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for held in folds:
            train = np.ones(len(rows), dtype=bool)
            train[held] = False
            estimates, fit = estimate(x[train], y[train], x[held], band)
            group = {k: sorted({rows[i][k] for i in held}) for k in GROUPS}
            outside = (y[held] < y[train].min()) | (y[held] > y[train].max())
            low, high = float(x[train, band].min()), float(x[train, band].max())
            extrapolated = (x[held, band] < low) | (x[held, band] > high)
            result = {
                "held_out": group,
                "train": int(train.sum()),
                "test": len(held),
                "references_outside_training_range": int(outside.sum()),
                "single_band_training_range_od": [low, high],
                "single_band_outside_training_range": int(extrapolated.sum()),
                "fit": fit,
                "errors": {},
            }
            for name, values in estimates.items():
                residual = values - y[held]
                result["errors"][name] = {
                    **metrics(residual),
                    "negative_estimates": int((values < 0).sum()),
                }
                errors.setdefault(name, []).extend(residual)
            scores.append(result)
        pooled = {k: metrics(np.asarray(v)) for k, v in errors.items()}
        for name in pooled:
            pooled[name]["negative_estimates"] = sum(
                s["errors"][name]["negative_estimates"] for s in scores
            )
            pooled[name]["equal_group_mae"] = float(
                np.mean([s["errors"][name]["mae"] for s in scores])
            )
    return {
        "format": "water-doc-evaluation-2",
        "scope": "Retrospective evaluation of user-declared labels. No independent provenance check.",
        "target": "dissolved organic carbon in water",
        "error_units": "mg/L",
        "bias": "estimate minus reference",
        "specimens": len(rows),
        "independent_blocks": len(folds),
        "single_band_nm": band_nm,
        "single_band_outside_training_range": sum(
            g["single_band_outside_training_range"] for g in scores
        ),
        "references_outside_training_range": sum(
            g["references_outside_training_range"] for g in scores
        ),
        "optical_position": packet["position"],
        "grid_nm": [axis[0], axis[-1]],
        "grid_sha256": hashlib.sha256(np.asarray(axis, dtype="<f8").tobytes()).hexdigest(),
        "channels": len(axis),
        "ridge_penalty": 1.0,
        "pls_max_components": 2,
        "labels_sha256": hashlib.sha256(data).hexdigest(),
        "packet_files": sorted(packet["packets"], key=lambda r: r["run"]),
        "pooled": pooled,
        "groups": scores,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    command = cli.add_subparsers(dest="command", required=True)
    for name in ("template", "evaluate"):
        p = command.add_parser(name)
        if name == "evaluate":
            p.add_argument("labels", type=Path)
            p.add_argument("--band-nm", type=float, required=True)
        p.add_argument("packets", nargs="+", type=Path)
        p.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    try:
        if args.command == "template":
            scans = packets(args.packets)["scans"]
            with args.out.open("x", newline="", encoding="utf-8") as fp:
                writer = csv.DictWriter(fp, fieldnames=HEADER)
                writer.writeheader()
                writer.writerows(scans)
        else:
            report = evaluate(args.packets, args.labels.read_bytes(), args.band_nm)
            text = json.dumps(report, allow_nan=False, indent=2) + "\n"
            with args.out.open("x", encoding="utf-8") as fp:
                fp.write(text)
    except (OSError, ValueError, csv.Error, FloatingPointError, np.linalg.LinAlgError) as err:
        cli.error(str(err))


if __name__ == "__main__":
    main()
