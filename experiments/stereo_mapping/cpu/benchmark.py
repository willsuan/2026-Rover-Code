"""Check numerical agreement with the saved evaluation and time matched frames."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import os
import platform

import cv2 as cv
import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from stereo_odometry import motion
from stereo_odometry.window.source import resolve
from study_io.opencv import serial

from .. import collect, filter, memory
from . import predict


def compare(reference, candidate, target, expected):
    """Geometry enters the next observation. Require it to remain identical."""
    a, b = reference.step, candidate.step
    if (
        not np.array_equal(a.pose.current_from_previous, b.pose.current_from_previous)
        or a.pose.inliers != b.pose.inliers
        or a.pose.inliers != expected["inliers"]
        or any(
            not np.array_equal(x.d, y.d) or not np.array_equal(x.weight, y.weight)
            for x, y in ((a.left_prior, b.left_prior), (a.right_prior, b.right_prior))
        )
        or not np.array_equal(reference.scale > 0, candidate.scale > 0)
        or float((reference.scale > 0).mean()) != expected["coverage"]
    ):
        raise ValueError("changed map or projection support")
    first = float(np.abs(reference.image - target).mean(dtype=float))
    second = float(np.abs(candidate.image - target).mean(dtype=float))
    if abs(first - expected["all"]["temporal"]) > 1e-8:
        raise ValueError("primary result not reproduced")
    delta = np.abs(reference.image - candidate.image)
    interval = np.abs(reference.scale - candidate.scale)
    rounded = np.abs(np.rint(reference.image) - np.rint(candidate.image))
    if (
        not np.isfinite(delta).all()
        or not np.isfinite(interval).all()
        or delta.max() > 1e-3
        or interval.max() > 1e-3
        or abs(first - second) > 2e-5
        or rounded.max() > 1
    ):
        raise ValueError("prediction outside roundoff envelope")
    return dict(
        previous_from_current=motion.invert(a.pose.current_from_previous).tolist(),
        mean=float(delta.mean(dtype=float)),
        peak=float(delta.max()),
        peak_scale=float(interval.max()),
        mae_change=second - first,
        byte_changes=int(np.count_nonzero(rounded)),
        pixels=target.size,
        max_byte=int(rounded.max()),
    )


def pair(history, images, engines, order, expected):
    """Both forward passes finish before the current right image is admitted."""
    estimates, lost = {}, {}
    for key in order:
        try:
            estimates[key] = engines[key].predict(history, images.left)
        except motion.Lost as exc:
            lost[key] = str(exc)
    if lost:
        if (
            len(lost) != 2
            or lost["reference"] != lost["native"]
            or expected["status"] != "lost"
            or expected["reason"] != lost["reference"]
        ):
            raise ValueError("different tracking decision")
        return memory.update(images, None), None, None
    if expected["status"] != "ok":
        raise ValueError("different accepted frame")
    # Repeat the same stereo work for each engine. Alternate the preceding
    # prediction order and reverse it for updates to balance cache effects.
    updated, elapsed = {}, {}
    for key in reversed(order):
        start = predict.timestamp()
        updated[key] = memory.update(images, estimates[key].step)
        update = predict.duration(start, predict.timestamp())
        elapsed[key] = dict(**estimates[key].elapsed, update=update)
        elapsed[key]["combined"] = {
            clock: update[clock] + elapsed[key]["prediction"][clock] for clock in update
        }
    a, b = updated["reference"], updated["native"]
    if any(
        not np.array_equal(x.d, y.d) or not np.array_equal(x.weight, y.weight)
        for x, y in ((a.measured, b.measured), (a.fused, b.fused))
    ):
        raise ValueError("different history")
    error = compare(estimates["reference"], estimates["native"], images.right, expected)
    return a, error, dict(first=order[0], **elapsed)


def summarize(errors, timings):
    def peak(k):
        return max(row[k] for row in errors)

    changes = sum(row["byte_changes"] for row in errors)
    pixels = sum(row["pixels"] for row in errors)
    if changes / pixels > 1e-4:
        raise ValueError("too many rounded intensity changes")
    numerics = dict(
        paired=len(errors),
        max_image=peak("peak"),
        max_scale=peak("peak_scale"),
        max_byte=peak("max_byte"),
        byte_changes=changes,
        pixels=pixels,
        max_mae_change=max(abs(row["mae_change"]) for row in errors),
        mean_absolute_difference=float(np.mean([row["mean"] for row in errors])),
    )
    summary = {}
    for stage in timings[0]["reference"]:
        summary[stage] = {}
        for clock in ("wall_ms", "cpu_ms"):
            values = np.array(
                [
                    [row[name][stage][clock] for row in timings]
                    for name in ("reference", "native")
                ]
            )
            a, b = values
            summary[stage][clock] = dict(
                p50=np.median(values, axis=1).tolist(),
                p95=np.percentile(values, 95, axis=1).tolist(),
                wins=int(np.sum(b < a)),
                median_paired_change=float(np.median(a - b)),
            )
    return numerics, summary


def benchmark(root, bundle, evidence, output, accelerated):
    variables = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    )
    if any(os.environ.get(name) != "1" for name in variables):
        raise ValueError("set the four host thread limits to one")
    checks = serial()
    cv.setRNGSeed(collect.SEED)
    models, model_id = filter.load(bundle)
    raw = evidence.read_bytes()
    saved = parse(raw)
    route = resolve(saved["section"])
    if saved["model"] != model_id or saved["archive"] != route.archive:
        raise ValueError("different primary replay")
    engines = {
        "reference": predict.Reference(models["temporal"]),
        "native": predict.Native(models["temporal"], accelerated=accelerated),
    }
    history, last = None, 0
    errors, timings = [], []
    for frame, expected in zip(route.frames(root), saved["rows"], strict=True):
        i, t, pair_data = frame
        if i != expected["index"] or t != expected["stamp_us"]:
            raise ValueError("mismatched frame identity")
        if history is None or t - last > collect.GAP_US:
            if expected["status"] != ("start" if history is None else "gap"):
                raise ValueError("changed capture boundary")
            history = memory.update(pair_data, None)
        else:
            order = ("reference", "native")
            if (i - route.first - 1) % 4 in (1, 2):
                order = order[::-1]
            history, error, elapsed = pair(history, pair_data, engines, order, expected)
            if error is not None:
                errors.append(dict(index=i, **error))
                timings.append(dict(index=i, **elapsed))
        last = t
        if len(errors) and len(errors) % 100 == 0:
            print(len(errors), flush=True)
    if not errors or len(errors) != saved["summary"]["counts"]["ok"]:
        raise ValueError("incomplete native comparison")
    numerics, elapsed = summarize(errors, timings)
    key = dict(
        model=model_id,
        primary=digest(raw),
        section=route.number,
        accelerated=accelerated,
        module=digest(Path(engines["native"].cpu.__file__).read_bytes()),
        code={
            name: digest((Path(__file__).parent / name).read_bytes())
            for name in ("mapping.cpp", "predict.py", "benchmark.py", "CMakeLists.txt")
        },
        checks=checks,
        numpy=np.__version__,
        python=platform.python_version(),
        system=platform.system(),
        machine=platform.machine(),
    )
    seal(
        output / "roundoff.json",
        canonical(dict(**key, frames=errors, summary=numerics)),
    )
    seal(
        output / "timings.json", canonical(dict(**key, frames=timings, summary=elapsed))
    )
    print(numerics, elapsed["prediction"], elapsed["combined"])


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("measurements", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--accelerate", action="store_true")
    a = p.parse_args()
    benchmark(a.root, a.model, a.measurements, a.output, a.accelerate)


if __name__ == "__main__":
    main()
