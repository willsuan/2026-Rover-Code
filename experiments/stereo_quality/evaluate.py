"""Group-held-out stereo confidence audit, with equal-support ranking comparisons."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import json
import cv2 as cv
import numpy as np

from .archives import SPLITS, sha
from .data import read
from .features import conventional, features
from .policy import network, predict, probability, POLICIES


def area(name, part):
    if part == "transfer":
        return name.rsplit("_", 1)[0]
    return {
        "MotorcycleE": "Motorcycle",
        "PianoL": "Piano",
        "PlaytableP": "Playtable",
    }.get(name, name)


def top(scores, count):
    if count < 1 or count > len(scores) or not np.isfinite(scores).all():
        raise ValueError("invalid_rank")
    return np.argpartition(-scores, count - 1)[:count]


def calibration(p, correct):
    # Keep both source counts and absolute calibration error, with fixed bins.
    bins = np.minimum((p * 10).astype(int), 9)
    count = np.bincount(bins, minlength=10)
    predicted = np.bincount(bins, weights=p, minlength=10)
    observed = np.bincount(bins, weights=correct, minlength=10)
    return dict(
        count=count.tolist(),
        expected=predicted.tolist(),
        correct=observed.tolist(),
        ece=float(np.abs(predicted - observed).sum() / len(p)),
        brier=float(np.mean((p - correct.astype(np.float32)) ** 2)),
    )


def score(images, ref, output, predictions, cut, mask):
    available = np.flatnonzero(output.valid & mask)
    if len(available) < 10:
        raise ValueError("insufficient_valid_disparities")
    # Randomize positions identically for all rankings to avoid raster-order bias on ties.
    index = np.random.default_rng(9117).permutation(available)
    predicted = output.disparity.ravel()[index].astype(float)
    truth = ref.disparity.ravel()[index].astype(float)
    offset = images.camera.offset_px
    scale = images.camera.f_px * images.camera.baseline_m
    if np.min(predicted + offset) <= 0 or np.min(truth + offset) <= 0:
        raise ValueError("disparity_sign")
    diff = np.abs(truth - predicted)
    relative = diff / (predicted + offset)
    metric = scale * relative / (truth + offset)
    scores = {name: x.ravel()[index] for name, x in predictions.items()}
    cycle = output.error.ravel()[index]
    p = scores["learned"]
    labels = int(mask.sum())

    def describe(ix):
        n = int(len(ix))
        if not n:
            return dict(
                accepted=0, coverage=0.0, bad_px=None, bad_10pct=None, depth_p95_m=None
            )
        return dict(
            accepted=n,
            coverage=n / labels,
            bad_px=float(np.mean(diff[ix] > 1.0)),
            bad_10pct=float(np.mean(relative[ix] > 0.1)),
            depth_p95_m=float(np.percentile(metric[ix], 95)),
        )

    matched = {
        str(k): {
            method: describe(top(value, round(len(index) * k * 0.01)))
            for method, value in scores.items()
        }
        for k in (50, 70, 90)
    }
    return dict(
        labeled=labels,
        candidates=len(index),
        matched=matched,
        raw=describe(np.arange(len(index))),
        consistency=describe(np.flatnonzero(cycle <= 1.0)),
        learned=describe(np.flatnonzero(p >= cut)),
        intersection=describe(np.flatnonzero((cycle <= 1.0) & (p >= cut))),
        calibration=calibration(p, diff <= 1.0),
    )


def evaluate(root, model, part):
    cv.setNumThreads(1)
    net, meta = network(model)
    if meta["manifest"] != sha(root / "manifest.json"):
        raise ValueError("dataset_mismatch")
    rows = []
    for name in SPLITS[part]:
        images, ref = read(root, name)
        for key in POLICIES:
            out = predict(images, key)
            x = features(images, out)
            scores = conventional(x)
            scores["learned"] = probability(net, x)
            cut = meta["thresholds"][key]
            rows.append(
                dict(
                    scene=name,
                    area=area(name, part),
                    mode=key,
                    width=images.camera.width,
                    height=images.camera.height,
                    threshold=cut,
                    all=score(images, ref, out, scores, cut, ref.evaluable),
                    visible=score(images, ref, out, scores, cut, ref.visible),
                )
            )
        print(part, name, flush=True)
    return dict(
        scope="public-stereo-confidence",
        split=part,
        pairs=len(SPLITS[part]),
        model=meta["model"],
        manifest=meta["manifest"],
        opencv=cv.__version__,
        numpy=np.__version__,
        summary=summary(rows),
        rows=rows,
    )


def summary(rows):
    out = {}
    for policy in POLICIES:
        group = [r for r in rows if r["mode"] == policy]
        data = {}
        for level in ("all", "visible"):

            def field(f):
                v = [f(r[level]) for r in group]
                return float(np.mean(v)) if all(q is not None for q in v) else None

            reference = {}
            for name in ("raw", "consistency", "learned", "intersection"):
                reference[name] = {
                    m: field(lambda r: r[name][m])
                    for m in ("coverage", "bad_px", "bad_10pct", "depth_p95_m")
                }
            matched = {}
            for rate in ("50", "70", "90"):
                matched[rate] = {
                    method: field(lambda r: r["matched"][rate][method]["bad_px"])
                    for method in ("cycle", "geometry", "learned")
                }
            clusters = defaultdict(list)
            for g in group:
                item = g[level]["matched"]["70"]
                clusters[g["area"]].append(
                    item["geometry"]["bad_px"] - item["learned"]["bad_px"]
                )
            effects = np.asarray([np.mean(c) for c in clusters.values()])
            boot = (
                np.random.default_rng(65424)
                .choice(effects, (10000, len(effects)))
                .mean(axis=1)
            )
            data[level] = dict(
                mean_by_pair=reference,
                equal_support_bad_px=matched,
                areas=len(effects),
                improved_areas=int((effects > 0).sum()),
                mean_area_reduction=float(effects.mean()),
                area_interval=np.quantile(boot, [0.025, 0.975]).tolist(),
                ece=field(lambda r: r["calibration"]["ece"]),
            )
        out[policy] = data
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("split", choices=SPLITS)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    result = evaluate(a.source, a.model, a.split)
    with a.output.open("x") as f:
        json.dump(result, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
        f.write("\n")
