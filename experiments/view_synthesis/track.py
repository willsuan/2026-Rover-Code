"""Audit calibrated direct refinement against independent position data."""

from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
import time

import cv2 as cv
import numpy as np

from rover_replay.records import canonical, digest
from stereo_odometry import aiding, audit, devon
from stereo_odometry.motion import invert
from . import align, conditions, dataset, evaluate, samples

ARMS = ("descriptors", "direct", "linear", "appearance", "full")
SPACING = 5


def estimate(stream, log, models, progress=None):
    rows = []
    start = time.perf_counter()
    for i, (r, (index, frame, _, pose, target)) in enumerate(
        zip(log, stream, strict=True)
    ):
        if r["index"] != index or (pose is None) != (r["reason"] is not None):
            raise ValueError("alignment stream")
        methods = {}
        s = None if pose is None else samples.surface(frame, every=SPACING)
        for k in ARMS:
            if pose is None:
                item = dict(accepted=False, reason=r["reason"], solve_ns=0)
            else:
                state = (
                    align.Step(pose, "original", 0, 0, 0.0)
                    if k == "descriptors"
                    else align.align(
                        s, pose, target.left, None if k == "direct" else models[k]
                    )
                )
                item = dict(
                    accepted=True,
                    transform=invert(state.query_from_source).tolist(),
                    points=state.points,
                    reason=state.reason,
                    iterations=state.iterations,
                    reduction=state.reduction,
                    solve_ns=0,
                )
            methods[k] = item
        rows.append(
            dict(
                first=index,
                second=index + 1,
                delta_us=r["dt_us"],
                methods=methods,
                matching_ns=0,
                tracks=0 if s is None else len(s),
            )
        )
        if progress and (i + 1) % 100 == 0:
            progress(f"{i + 1}/{len(log)} in {time.perf_counter() - start:.2f}s")
    return rows


def report(rows, rotation, gps, stamps, events):
    if (
        len(rows) != len(gps) - 1
        or len(gps) != len(stamps)
        or any(r["delta_us"] != stamps[i + 1] - stamps[i] for i, r in enumerate(rows))
    ):
        raise ValueError("reference alignment")
    # A failed correction keeps the source estimate for all comparisons.
    # A failed source estimate remains a chain break for all comparisons.
    for r in rows:
        methods = r["methods"]
        if (
            set(methods) != set(ARMS)
            or len({m["accepted"] for m in methods.values()}) != 1
        ):
            raise ValueError("different coverage")
        if methods["descriptors"]["accepted"]:
            for name, m in methods.items():
                conditions.rigid(m["transform"])
                if (
                    m["reason"] != "refined"
                    and m["transform"] != methods["descriptors"]["transform"]
                ):
                    raise ValueError("fallback changed")
        elif len({m["reason"] for m in methods.values()}) > 1:
            raise ValueError("different rejections")

    def compare(data, k):
        scores = audit.score(data, rotation, gps, k)
        scores.pop("compute_ms")
        scores.pop("estimated_enu_prefix")
        return scores

    table = {}
    for name in ARMS:
        visual = compare(rows, name)
        reasons = Counter(r["methods"][name]["reason"] for r in rows)
        # Only report a terminal tilt-aided result for an intact sequence.
        tilt = None
        if visual["continuous"] and events:
            aux, _ = aiding.apply(rows, name, rotation, stamps, events, 0.0)
            aided = [dict(matching_ns=0, methods={"tilt": item}) for item in aux]
            tilt = compare(aided, "tilt")
        table[name] = dict(status=dict(reasons), visual=visual, tilt=tilt)
    return table


def run(source, transforms, points, models, split, out, *, verify=False):
    cv.setNumThreads(1)
    nets = evaluate.bank(points, models)
    data, signature = conditions.load(source, transforms, split)
    stream = conditions.windows(source, split, data)
    rows = estimate(stream, data, nets, progress=lambda s: print(s, flush=True))
    raw = canonical(rows)
    # All estimators have finished before the scorer can see the reference.
    number = conditions.ROUTES[split]
    rotation, gps = audit.reference(source, number)
    stamps = devon.times(source, number)
    events = aiding.observations(source, stamps)
    results = report(rows, rotation, gps, stamps, events)
    summary = dict(
        experiment="direct-alignment-v1",
        split=split,
        recording=conditions.identity(split),
        conditions=signature,
        arms=ARMS,
        spacing=SPACING,
        models={k: v.identity for k, v in nets.items() if k in ARMS},
        code={
            p.name: digest(p.read_bytes())
            for p in map(Path, (__file__, align.__file__))
        },
        reference_m=float(np.linalg.norm(np.diff(gps, axis=0), axis=1).sum()),
        decisions=digest(raw),
        results=results,
    )
    dataset.writes(out / "steps.json", raw, verify)
    data = canonical(summary)
    dataset.writes(out / "report.json", data, verify)
    return digest(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "conditions", "points", "models", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("split", choices=("dev", "test"))
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    print(
        run(a.source, a.conditions, a.points, a.models, a.split, a.out, verify=a.verify)
    )


if __name__ == "__main__":
    main()
