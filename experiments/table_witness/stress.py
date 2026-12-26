"""Stress the two-view registration check independently of the grasp trial."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2 as cv
import numpy as np
from grasp_revisit import recording as R
from rover_replay.records import canonical, digest

from . import calibrate as C, fixture as F, measure as M

COUNT = 96
START = 1287110000
PILOT = 1287112000


def sample(seed, key, limits):
    actual = F.surveyed()
    images = F.pair(seed, key, actual)
    reported = F.reported(actual, seed, key)
    views, joint = M.inspect(reported, images)
    one = M.assess(views, monocular=True)
    plate = M.assess(views, witnesses=False)
    errors = {}
    for name, choice in (("joint", joint), ("plate", plate), ("one", one)):
        if choice.candidate is not None:
            errors[name] = F.localization_mm(seed, key, choice.candidate)
    if limits.strict(joint):
        errors["strict"] = errors["joint"]
    return dict(
        seed=seed,
        condition=key,
        input=[digest(im.tobytes()) for im in images],
        before_mm=F.localization_mm(seed, key, M.Change()),
        radius_mm=limits.radius(joint),
        after_mm=errors,
        decision=asdict(joint),
        plate_only=plate.reason,
        one_eye=one.reason,
    )


def describe(values):
    if not values:
        return None
    data = np.asarray(values, float)
    return dict(
        n=len(values),
        median=float(np.median(data)),
        p95=float(np.quantile(data, 0.95)),
        largest=float(data.max()),
    )


def report(rows, limits):
    active = [r for r in rows if "joint" in r["after_mm"]]
    methods = {}
    for k in ("joint", "one", "plate", "strict"):
        result = [r["after_mm"][k] for r in rows if k in r["after_mm"]]
        methods[k] = dict(
            holds=len(rows) - len(result),
            over_one_mm=sum(v > 1 for v in result),
            over_five_mm=sum(v > 5 for v in result),
            error_mm=describe(result),
        )
    return dict(
        starts=len(rows),
        measured_before_mm=describe([r["before_mm"] for r in rows]),
        reasons=dict(Counter(v["decision"]["reason"] for v in rows)),
        methods=methods,
        supported=len(active),
        coverage=dict(
            n=len(active),
            fixed=sum(r["after_mm"]["joint"] <= limits.fixed_mm for r in active),
            variable=sum(r["after_mm"]["joint"] <= r["radius_mm"] for r in active),
            radius_mm=describe([r["radius_mm"] for r in active]),
        ),
    )


def run(limits, pilot):
    groups = {}
    n = 8 if pilot else COUNT
    start = PILOT if pilot else START
    for key in F.CONDITIONS:
        rows = [sample(start + i, key, limits) for i in range(n)]
        result = report(rows, limits)
        groups[key] = dict(**result, rows=rows)
        print(key, result["reasons"], result["methods"]["joint"], flush=True)
    # Only metadata changes between these three conditions. All decoded
    # evidence starts from exactly the same grayscale bytes.
    for i in range(n):
        fixed = [
            groups[k]["rows"][i]["input"]
            for k in ("nominal", "common", "one_eye", "tilt")
        ]
        if any(v != fixed[0] for v in fixed):
            raise ValueError("changed marker pixels in a metadata-only intervention")
    return dict(
        format="table-marker-stress-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        calibration=limits.key,
        start=start,
        groups=groups,
        source=digest(Path(__file__).read_bytes()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("limits", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    doc = run(C.Limits.read(a.limits, a.pilot), a.pilot)
    print(R.save(a.output, canonical(doc) + b"\n", a.verify))


if __name__ == "__main__":
    main()
