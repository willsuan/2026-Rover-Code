"""Compare complete routes while keeping the current right view out of inference."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from rover_replay.records import canonical, digest, seal
from stereo_odometry import motion
from stereo_odometry.window.source import resolve
from study_io.opencv import serial

from . import collect, filter, geometry as g, memory, rays, render


def consistency(camera, predicted, measured):
    """A same-rig stereo proxy, never an independent measure of 3D accuracy."""
    ref = g.project(camera, measured, g.right_from_left(camera))
    d = predicted.step.right_prior
    s = predicted.single
    mask = (ref.weight >= 0.2) & (ref.d >= 2) & d.valid & s.valid
    if not mask.any():
        return None
    out = dict(coverage=float(mask.mean()))
    for name, depth in (("single", s), ("fused", d)):
        error = np.abs(depth.d[mask] - ref.d[mask])
        out[name + "_mae"] = float(error.mean(dtype=float))
        out[name + "_bad1"] = float((error > 1).mean())
    return out


def rank_error(error, uncertainty, fraction=0.7):
    """Retain exactly floor(fraction * n) rays under each ranking on one frame."""
    n = max(1, int(len(error) * fraction))
    chosen = np.argpartition(uncertainty, n - 1)[:n]
    return float(error[chosen].mean(dtype=float))


def scores(prediction, target):
    both = prediction.seen & prediction.seen_single
    errors = {k: np.abs(prediction.images[k] - target) for k in render.METHODS}
    all_pixels = {k: float(e.mean(dtype=float)) for k, e in errors.items()}
    if not np.isfinite(list(all_pixels.values())).all():
        raise ValueError("invalid projected image")
    info = dict(
        all=all_pixels,
        coverage=float(prediction.seen.mean()),
        coverage_single=float(prediction.seen_single.mean()),
        intersection=float(both.mean()),
    )
    if both.any():
        info["common"] = {
            k: float(e[both].mean(dtype=float)) for k, e in errors.items()
        }
        same_error = errors["temporal"][both]
        info["retained"] = {
            k: rank_error(same_error, uncertainty[both])
            for k, uncertainty in prediction.scale.items()
        }
        interval = np.log(10.0) * prediction.scale["temporal"][both]
        info["interval"] = float((same_error <= interval).mean())
        info["half_width"] = float(interval.mean(dtype=float))
    return info


def refusal(history, left, target):
    held = float(cv.absdiff(history.pair.right, target).mean())
    direct = float(cv.absdiff(left, target).mean())
    return dict(
        all={k: direct if k == "left" else held for k in render.METHODS},
        coverage=0.0,
        coverage_single=0.0,
        intersection=0.0,
    )


def evaluate(root, section, models, *, progress=None):
    checks = serial()
    cv.setRNGSeed(collect.SEED)
    route = resolve(section)
    rows, timings = [], []
    history = None
    previous_us = 0
    for i, t, pair in route.frames(root):
        row = dict(index=i, stamp_us=t)
        prediction = None
        if history is None or t - previous_us > collect.GAP_US:
            row["status"] = "start" if history is None else "gap"
        else:
            try:
                prediction = render.form(history, pair.left, models)
            except motion.Lost as exc:
                row.update(status="lost", reason=str(exc))
                row.update(refusal(history, pair.left, pair.right))
            else:
                row.update(status="ok", inliers=prediction.step.pose.inliers)
                row.update(scores(prediction, pair.right))

        # The held-out target is admitted to stereo processing only below this line.
        step = prediction.step if prediction is not None else None
        start = perf_counter()
        history = memory.update(pair, step)
        elapsed = 1000 * (perf_counter() - start)
        if prediction is not None:
            row["consistency"] = consistency(pair.camera, prediction, history.measured)
            timing = dict(index=i, update=elapsed, **prediction.elapsed_ms)
            timing["combined"] = timing["prediction"] + elapsed
            timings.append(timing)
        previous_us = t
        rows.append(row)
        if progress and len(rows) % 100 == 0:
            progress(len(rows))
    return rows, timings, checks


def bootstrap(values, *, block=32, draws=3000):
    """Circular moving blocks over time-ordered paired differences."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not len(x):
        raise ValueError("empty interval")
    rng = np.random.default_rng(collect.SEED)
    block = min(block, len(x))
    n, r = divmod(len(x), block)
    starts = rng.integers(0, len(x), size=(draws, n + 1))
    prefix = np.cumsum(np.concatenate(([0.0], x, x[:block])))
    sums = (prefix[starts[:, :n] + block] - prefix[starts[:, :n]]).sum(axis=1)
    sums += prefix[starts[:, -1] + r] - prefix[starts[:, -1]]
    return np.percentile(sums / len(x), [2.5, 97.5]).tolist()


def summarize(rows):
    counts = {
        k: sum(row["status"] == k for row in rows)
        for k in ("start", "gap", "lost", "ok")
    }
    trial = [row for row in rows if "all" in row]
    common = [row for row in rows if "common" in row]
    if not trial or not common:
        raise ValueError("no comparable predictions")

    def mean(rows, key):
        return float(np.mean([row[key] for row in rows]))

    def group(key):
        valid = [row[key] for row in trial if row.get(key) is not None]
        return {k: mean(valid, k) for k in valid[0]} if valid else {}

    out = dict(
        counts=counts,
        trials=len(trial),
        visible_trials=len(common),
        coverage=mean(trial, "coverage"),
        coverage_single=mean(trial, "coverage_single"),
        intersection=mean(trial, "intersection"),
        interval=mean(common, "interval"),
        half_width=mean(common, "half_width"),
        **{key: group(key) for key in ("all", "common", "retained", "consistency")},
    )
    comparisons = {}
    for k in render.METHODS:
        if k == "temporal":
            continue
        gain = np.asarray([row["all"][k] - row["all"]["temporal"] for row in trial])
        worst = int(gain.argmin())
        comparisons[k] = dict(
            mean=float(gain.mean()),
            wins=int((gain > 0).sum()),
            ties=int((gain == 0).sum()),
            losses=int((gain < 0).sum()),
            interval=bootstrap(gain),
            worst=float(gain[worst]),
            worst_index=trial[worst]["index"],
        )
    return dict(out, comparisons=comparisons)


def timing_summary(timings):
    keys = set(timings[0]) - {"index"}
    return {
        key: np.percentile([row[key] for row in timings], [50, 95]).tolist()
        for key in sorted(keys)
    }


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("section", type=int)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    route = resolve(a.section)
    models, identity = filter.load(a.model)
    start = perf_counter()

    def progress(index):
        print(index, round(perf_counter() - start, 2), flush=True)

    rows, timings, checks = evaluate(a.root, a.section, models, progress=progress)
    if len(rows) != route.last - route.first + 1:
        raise ValueError("incomplete replay")
    result = summarize(rows)
    info = dict(
        model=identity,
        section=a.section,
        archive=route.archive,
        version=1,
        opencv=checks,
        numpy=np.__version__,
        code={
            f.name: digest(f.read_bytes())
            for f in map(
                Path,
                (
                    g.__file__,
                    memory.__file__,
                    filter.__file__,
                    rays.__file__,
                    render.__file__,
                    collect.__file__,
                    __file__,
                ),
            )
        },
        rows=rows,
        summary=result,
    )
    seal(a.output / "measurements.json", canonical(info))
    seal(
        a.output / "timings.json",
        canonical(
            dict(
                timing=timings,
                p50_p95=timing_summary(timings),
            )
        ),
    )
    print(result)


if __name__ == "__main__":
    main()
