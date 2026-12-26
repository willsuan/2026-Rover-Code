"""Pair the frozen numerical mixture and a native substitute on section 08."""

from __future__ import annotations

from argparse import ArgumentParser
import os
from pathlib import Path
import platform

import cv2 as cv
import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from stereo_odometry import motion
from stereo_odometry.window.source import resolve
from study_io.opencv import serial

from ... import collect, filter, memory
from ...cpu import predict
from .. import PRIMARY, bank, compare, fit
from . import Native

ENGINES = ("reference", "native")


def display(model, base, sites):
    """Both paths must write a full image and return the sparse brightness scale."""
    value = model.predict(sites.data)
    image = base.image.copy()
    image.ravel()[sites.indices] = value.intensity
    return image, value.scale


def totals(base, samples, elapsed):
    result = {}
    for name in ENGINES:
        network = elapsed[name]
        extra = {k: samples[k] + network[k] for k in base}
        result[name] = dict(
            mixture=network,
            completion=extra,
            prediction={k: base[k] + extra[k] for k in base},
        )
    return dict(base=base, proposal=samples, **result)


def compare_outputs(outputs):
    (a, x), (b, y) = (outputs[k] for k in ENGINES)
    if any(
        u.dtype != np.float32
        or v.dtype != np.float32
        or not np.array_equal(u, v)
        or not np.isfinite(u).all()
        for u, v in ((a, b), (x, y))
    ):
        raise ValueError("completion roundoff changed")


def matched(engines, base, history, left, order):
    frame = base.predict(history, left)
    start = predict.timestamp()
    sites = bank.describe(history.pair, left, frame.step)
    sampling = predict.duration(start, predict.timestamp())
    outputs, timings = {}, {}
    for key in order:
        start = predict.timestamp()
        outputs[key] = display(engines[key], frame, sites)
        timings[key] = predict.duration(start, predict.timestamp())
    compare_outputs(outputs)
    supported = frame.scale > 0
    image, scale = outputs["native"]
    if (
        not np.array_equal(np.flatnonzero(~supported), sites.indices)
        or not np.array_equal(frame.image[supported], image[supported])
        or scale.shape != sites.indices.shape
    ):
        raise ValueError("changed transport support")
    elapsed = totals(frame.elapsed["prediction"], sampling, timings)
    return frame, image, len(scale), elapsed


def replay(frames, expected, base, engines):
    cv.setRNGSeed(collect.SEED)
    allowed = {r["index"] for r in expected}
    history = None
    previous = 0
    rows, times = [], []
    for index, stamp, pair in frames:
        if index not in allowed:
            history = None
            continue
        old = expected[len(rows)]
        row = dict(index=index, stamp_us=stamp)
        step = None
        if history is None or stamp - previous > collect.GAP_US:
            row["status"] = "start" if history is None else "gap"
        else:
            order = ENGINES[::-1] if len(times) % 4 in (1, 2) else ENGINES
            try:
                frame, image, count, elapsed = matched(
                    engines, base, history, pair.left, order
                )
            except motion.Lost as exc:
                row.update(status="lost", reason=str(exc))
            else:
                # Both images and error scales have passed strict equality.
                step = frame.step
                row.update(
                    status="ok",
                    pixels=image.size,
                    completed=count,
                    inliers=step.pose.inliers,
                    coverage=compare.average(frame.scale > 0),
                    carry=compare.average(np.abs(frame.image - pair.right)),
                    adaptive=compare.average(np.abs(image - pair.right)),
                )
                times.append(dict(index=index, first=order[0], **elapsed))
        if (
            any(row[k] != old[k] for k in ("index", "stamp_us", "status"))
            or row.get("reason") != old.get("reason")
            or (
                step is not None
                and (
                    row["coverage"] != old["coverage"]
                    or row["inliers"] != old["inliers"]
                    or abs(row["carry"] - old["all"]["carry"]) > 1e-8
                    or abs(row["adaptive"] - old["all"]["adaptive"]) > 1e-8
                )
            )
        ):
            raise ValueError("changed evaluation")
        history = memory.update(pair, step)
        rows.append(row)
        previous = stamp
        if len(rows) % 200 == 0:
            print("checked", len(rows), flush=True)

    if len(rows) != len(expected) or not times:
        raise ValueError("incomplete section replay")
    return rows, times


def summarize(rows, times):
    accepted = [row for row in rows if row["status"] == "ok"]
    if [r["index"] for r in accepted] != [r["index"] for r in times]:
        raise ValueError("unpaired timing")
    timing = {}
    for stage in ("mixture", "completion", "prediction"):
        timing[stage] = {}
        for clock in ("cpu_ms", "wall_ms"):
            a, b = np.array([[row[k][stage][clock] for row in times] for k in ENGINES])
            timing[stage][clock] = dict(
                p50=np.median([a, b], axis=1).tolist(),
                p95=np.percentile([a, b], 95, axis=1).tolist(),
                faster=int(np.sum(b < a)),
                median_saved=float(np.median(a - b)),
            )

    def passes(record):
        return (
            record["p50"][1] <= 0.85 * record["p50"][0]
            and record["p95"][1] <= record["p95"][0]
        )

    return dict(
        accepted=len(accepted),
        completed=sum(r["completed"] for r in accepted),
        pixels=sum(r["pixels"] for r in accepted),
        prefer_native=all(
            passes(timing[stage]["cpu_ms"]) for stage in ("mixture", "completion")
        ),
        timing=timing,
    )


def run(root, study, output):
    limits = (
        "VECLIB_MAXIMUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
    )
    if any(os.environ.get(name) != "1" for name in limits):
        raise ValueError("set serial thread limits")
    checks = serial()
    folder = study / "completion"
    bundle, parent = filter.load(study / "model.json")
    models, key = fit.load(folder, parent)
    base = predict.Native(bundle["temporal"], accelerated=True)
    route = resolve(PRIMARY)
    engines = dict(reference=models["adaptive"], native=Native(models["adaptive"]))
    raw = (folder / f"section{PRIMARY}.json").read_bytes()
    previous = parse(raw)
    source = Path(__file__).parent
    if (
        not previous["accelerated"]
        or previous["section"] != PRIMARY
        or previous["archive"] != route.archive
        or previous["parent"] != parent
        or previous["model"] != key
        or previous["module"] != digest(Path(base.cpu.__file__).read_bytes())
        or previous["opencv"] != checks
        or previous["summary"] != compare.summarize(previous["rows"])
        or any(
            previous["code"][name] != digest((source.parent / name).read_bytes())
            for name in ("engine.py", "compare.py")
        )
        or [r["index"] for r in previous["rows"]]
        != [i for a, b in compare.windows(route) for i in range(a, b + 1)]
    ):
        raise ValueError("different initial completion run")

    rows, times = replay(route.frames(root), previous["rows"], base, engines)
    summary = summarize(rows, times)
    proof = canonical(
        dict(
            section=PRIMARY,
            primary=digest(raw),
            model=key,
            base=parent,
            module=digest(Path(engines["native"].cpu.__file__).read_bytes()),
            code={
                name: digest((source / name).read_bytes())
                for name in (
                    "PROTOCOL.md",
                    "mixture.cpp",
                    "CMakeLists.txt",
                    "__init__.py",
                    "benchmark.py",
                )
            },
            machine=platform.machine(),
            python=platform.python_version(),
            numpy=np.__version__,
            rows=rows,
        )
    )
    seal(output / "parity.json", proof)
    seal(
        output / "timings.json",
        canonical(dict(parity=digest(proof), frames=times, summary=summary)),
    )
    print(summary)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.root, args.study, args.output)


if __name__ == "__main__":
    main()
