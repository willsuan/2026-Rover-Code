"""Freeze on tune pairs, then evaluate on disjoint samples with unchanged cutoffs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .dataset import load
from .model import SEEDS, restore, scores

METHODS = ("template", "single", "ensemble", "joint")
BUDGETS = {"strict": 0, "screen": 1}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def weights(folder):
    paths = [folder / f"model_{s}.npz" for s in SEEDS]
    return {p.name: sha(p) for p in paths}


def predict(rows, patches, folder):
    nets = [restore(folder / f"model_{s}.npz") for s in SEEDS]
    single = scores(nets[:1], patches)
    ensemble = scores(nets, patches)
    template = rows["template"].astype(float)
    # Fixed fusion, before threshold selection. Reward positive agreement
    # with the nominal head independently of network confidence.
    return dict(
        template=template,
        single=single,
        ensemble=ensemble,
        joint=ensemble + 18.0 * (template - 0.75),
    )


def metrics(rows, accepted):
    target = rows["label"] == "pick"
    hit = rows["hit"]
    n = int(target.sum())
    return dict(
        positives=n,
        negatives=int((~target).sum()),
        hits=int((accepted & hit).sum()),
        wrong_point=int((accepted & target & ~hit).sum()),
        wrong_tool=int((accepted & ~target).sum()),
        abstained_targets=int((~accepted & target).sum()),
        paired_success=int((accepted[::2] & hit[::2] & ~accepted[1::2]).sum()),
    )


def choose(rows, s, allowed):
    eligible = rows["x"] >= 0
    if not eligible.any() or not np.isfinite(s).all():
        raise ValueError("no finite candidates")
    ix = np.argsort(-s, kind="stable")
    order = ix[eligible[ix]]
    hits = np.cumsum(rows["hit"][order])
    target = rows["label"][order] == "pick"
    wrong = np.cumsum(target & ~rows["hit"][order])
    false = np.cumsum(~target)
    unique = np.r_[s[order][1:] != s[order][:-1], True]
    valid = np.where(unique & (wrong <= allowed) & (false <= allowed))[0]
    if not len(valid) or hits[valid].max() == 0:
        return float(s.max() + 1.0)
    # Smallest accepted set achieving the maximum hit count. Center the
    # cutoff in the unused gap to reduce conversion boundary sensitivity.
    k = int(valid[np.argmax(hits[valid])])
    top = float(s[order[k]])
    return (top + float(s[order[k + 1]])) * 0.5 if k + 1 < len(order) else top - 1.0


def assess(rows, outputs, thresholds):
    result = {}
    for method, values in outputs.items():
        yes = (rows["x"] >= 0) & (values >= thresholds[method])
        styles = {}
        for group in sorted(set(rows["style"])):
            mask = rows["style"] == group
            styles[str(group)] = metrics(rows[mask], yes[mask])
        negatives = {
            str(k): dict(
                total=int((rows["label"] == k).sum()),
                accepted=int((yes & (rows["label"] == k)).sum()),
            )
            for k in sorted(set(rows["label"]))
            if k != "pick"
        }
        result[method] = dict(
            overall=metrics(rows, yes), by_style=styles, negative_types=negatives
        )
    return result


def freeze(tune, folder, path):
    rows, patches = load(tune, "tune")
    output = predict(rows, patches, folder)
    manifest = dict(
        schema=1,
        scope="synthetic",
        models=weights(folder),
        tune_sha256=sha(tune),
        primary="joint",
        comparator="template",
        thresholds={},
        metrics={},
    )
    for name, budget in BUDGETS.items():
        cut = {k: choose(rows, s, budget) for k, s in output.items()}
        manifest["thresholds"][name] = cut
        manifest["metrics"][name] = assess(rows, output, cut)
    with path.open("x") as handle:
        json.dump(manifest, handle, sort_keys=True, indent=2, allow_nan=False)
    return manifest


def bootstrap(rows, a, b):
    """Stratified by appearance, keeping both members of a pair together."""
    rng = np.random.default_rng(48072)
    y = rows["hit"][::2]
    reference = a[::2] & y & ~a[1::2]
    new = b[::2] & y & ~b[1::2]
    delta = new.astype(int) - reference.astype(int)
    styles = rows["style"][::2]
    total = np.zeros(5000)
    for key in sorted(set(styles)):
        d = delta[styles == key]
        total += rng.choice(d, size=(5000, len(d)), replace=True).sum(1)
    return dict(
        recovered=int((delta > 0).sum()),
        lost=int((delta < 0).sum()),
        gain=float(delta.mean()),
        interval=np.percentile(total / len(delta), [2.5, 97.5]).tolist(),
    )


def evaluate(test, folder, config, out):
    cfg = json.loads(config.read_text())
    if cfg["models"] != weights(folder):
        raise ValueError("weights changed after calibration")
    rows, patches = load(test, "test")
    output = predict(rows, patches, folder)
    out.mkdir(exist_ok=False, parents=True)
    report = dict(
        scope="synthetic",
        test_sha256=sha(test),
        config_sha256=sha(config),
        metrics={},
        paired={},
    )
    for name, cut in cfg["thresholds"].items():
        report["metrics"][name] = assess(rows, output, cut)
        yes = {
            method: (rows["x"] >= 0) & (values >= cut[method])
            for method, values in output.items()
        }
        report["paired"][name] = bootstrap(rows, yes["template"], yes["joint"])
    with (out / "predictions.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow([*rows.dtype.names, *METHODS[1:]])
        for i, row in enumerate(rows):
            w.writerow([*row, *[output[key][i] for key in METHODS[1:]]])
    (out / "summary.json").write_text(
        json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n"
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=["freeze", "evaluate"])
    p.add_argument("dataset", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("calibration", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(3)
    if args.operation == "freeze":
        report = freeze(args.dataset, args.models, args.calibration)
    else:
        if not args.output:
            p.error("provide --output for evaluation")
        report = evaluate(args.dataset, args.models, args.calibration, args.output)
    for name, methods in report["metrics"].items():
        for k, stats in methods.items():
            print(name, k, stats["overall"])
