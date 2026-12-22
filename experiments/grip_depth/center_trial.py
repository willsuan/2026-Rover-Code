"""Fixed-weight evaluation of upper-surface recentering on new scenes."""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from .center import recenter
from .proposal import propose
from .scene import make, KNOWN, UNSEEN, DISTORTIONS
from .shadow import OfflineEnsemble


def setup(folder):
    global net
    cv.setNumThreads(1)
    net = OfflineEnsemble(folder)


def one(job):
    seed, style, other = job
    result = []
    for label in ("pick", other):
        view, truth = make(seed, label, style)
        pred = propose(view)
        correction = recenter(view, pred)
        joint = -1.0e6
        if pred.pixel is not None:
            _, score = net.infer(pred.patch)
            joint = score + 18.0 * (pred.score - 0.75)
        # Only the scorer has access to truth.
        record = dict(
            seed=seed,
            style=style,
            label=label,
            joint=joint,
            accepted=bool(joint >= net.thresholds["strict"]["joint"]),
            correction=correction.reason,
        )
        for key, point in (("original", pred), ("centered", correction)):
            record[key + "_visible"] = point.pixel is not None
            record[key + "_hit"] = truth.hit(point.pixel)
            error = angle = None
            if truth.target and point.point_m is not None:
                offset = np.array(point.point_m) - truth.center
                error = float(np.linalg.norm(np.cross(offset, truth.axis)))
                angle = float(
                    np.degrees(
                        np.arccos(
                            np.clip(abs(np.dot(truth.axis, pred.direction)), 0.0, 1.0)
                        )
                    )
                )
            record[key + "_error_m"] = error
            record[key + "_angle_deg"] = angle
        result.append(record)
    return result


def summary(rows, method):
    accepted = [r for r in rows if r["accepted"] and r[method + "_visible"]]
    target = [r for r in accepted if r["label"] == "pick"]
    hits = [r for r in target if r[method + "_hit"]]
    return dict(
        pairs=len(rows) // 2,
        accepted_targets=len(target),
        hits=len(hits),
        wrong_point=len(target) - len(hits),
        wrong_tool=len(accepted) - len(target),
        p95_lateral_m=float(np.percentile([r[method + "_error_m"] for r in target], 95))
        if target
        else None,
        p95_axis_deg=float(
            np.percentile([r[method + "_angle_deg"] for r in target], 95)
        )
        if target
        else None,
    )


def main(models, out, workers):
    labels = KNOWN + UNSEEN
    jobs = []
    seed = 5170000
    rng = np.random.default_rng(seed)
    for k, style in enumerate(DISTORTIONS):
        order = rng.permutation(labels * 60)
        jobs.extend((seed + 10000 * k + i, style, str(v)) for i, v in enumerate(order))
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    with ProcessPoolExecutor(
        max_workers=workers, initializer=setup, initargs=(models,)
    ) as pool:
        for pair in pool.map(one, jobs, chunksize=8):
            rows.extend(pair)
    report = dict(
        scope="synthetic", threshold="strict_joint", first_seed=seed, results={}
    )
    for method in ("original", "centered"):
        report["results"][method] = dict(
            overall=summary(rows, method),
            groups={
                style: summary([r for r in rows if r["style"] == style], method)
                for style in DISTORTIONS
            },
        )
    common = [
        r
        for r in rows
        if r["label"] == "pick" and r["accepted"] and r["centered_visible"]
    ]
    error = np.array([[r["original_error_m"], r["centered_error_m"]] for r in common])
    if len(common):
        delta = error[:, 1] - error[:, 0]
        draws = np.concatenate(
            [rng.choice(delta, size=(100, len(delta))).mean(axis=1) for _ in range(50)]
        )
        report["paired"] = dict(
            n=len(common),
            mean_change_m=float(delta.mean()),
            interval_m=np.percentile(draws, [2.5, 97.5]).tolist(),
            p95_before_after_m=np.percentile(error, 95, axis=0).tolist(),
        )
    with (out / "predictions.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print({k: v["overall"] for k, v in report["results"].items()})
    print(report.get("paired"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    main(args.models, args.output, args.workers)
