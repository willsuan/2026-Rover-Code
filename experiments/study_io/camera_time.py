"""Retime the original camera workloads after disabling OpenCV parallel regions."""

from __future__ import annotations

import argparse
from collections import defaultdict
import os
from pathlib import Path
import platform

import cv2
import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from . import opencv


def compare_masks(before, after):
    """Compare every output, image, reason and invocation order independently of timing."""
    first = parse(before)
    second = parse(after)
    for item in (first, second):
        if (
            item["scope"] != "synthetic"
            or item["n"] != len(item["rows"])
            or item["outputs"]
            != digest(canonical([r["outputs"] for r in item["rows"]]))
        ):
            raise ValueError("incomplete timed results")
        for row in item["rows"]:
            if any(type(v) is not int or v <= 0 for v in row.pop("ns").values()):
                raise ValueError("invalid elapsed time")
        for key in ("summary", "threads", "machine"):
            item.pop(key, None)
    if first != second:
        raise ValueError("a timed survey input or decision changed")
    return first["outputs"]


def terrain(root, baseline, out, name):
    from single_survey import timing as depth
    from stereo_height import timing as stereo

    raw = baseline.read_bytes()
    if name == "depth":
        depth.bench(
            root / "hazards",
            root / "survey-hold",
            root / "survey-models",
            root / "survey-graphs",
            out,
        )
    elif name == "stereo":
        stereo.run(
            root / "height-pairs", root / "height-models", root / "height-graphs", out
        )
    else:
        raise ValueError("unexpected terrain benchmark")
    measured = out.read_bytes()
    key = compare_masks(raw, measured)
    return dict(
        observations=key,
        summary=parse(measured)["summary"],
        measurements=digest(measured),
        original=digest(raw),
    )


def motion(root, baseline, out):
    from visual_motion import compare_lean as run

    raw = baseline.read_bytes()
    expected = parse(raw)
    if (
        expected["format"] != "lean-comparison-1"
        or expected["pilot"] is not False
        or expected["test"] is not True
        or expected["code"] != digest(Path(run.__file__).read_bytes())
    ):
        raise ValueError("different tracking workload")
    archive = root / "vision"
    observer, models = run.load(
        archive, root / "wheel-net", root / "camera-gate", root / "lean-gate"
    )
    if {k: v.key for k, v in models.items()} != expected["models"]:
        raise ValueError("different tracking weights")
    cv2.setRNGSeed(30)
    times = defaultdict(lambda: defaultdict(list))
    stream = {}
    for part in run.V.EVAL:
        repo = run.A.repository(archive, part, pilot=False)
        if expected["inputs"][part] != repo.inventory()[1]:
            raise ValueError("different camera collection")
        chosen = np.linspace(0, repo.recipe["groups"] - 1, 6, dtype=int)
        stream[part] = [
            run.pixels(repo, int(i), observer, models, times) for i in chosen
        ]
        if canonical(stream[part]) != canonical(expected["streaming"][part]):
            raise ValueError("different tracking decisions")
        print(part, flush=True)
    if set(stream) != set(expected["streaming"]):
        raise ValueError("missing tracking condition")
    summary = {
        k: {m: run.bench.timing(v) for m, v in values.items()}
        for k, values in times.items()
    }
    measured = canonical(dict(summary=summary, ns=times, streaming=stream)) + b"\n"
    seal(out, measured)
    return dict(
        observations=digest(canonical(stream)),
        summary=summary,
        measurements=digest(measured),
        original=digest(raw),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("depth", "stereo", "motion"))
    p.add_argument("root", type=Path)
    p.add_argument("baseline", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    opencv.serial()
    path = a.out / "rows.json"
    result = (
        motion(a.root, a.baseline, path)
        if a.task == "motion"
        else terrain(a.root, a.baseline, path, a.task)
    )
    report = dict(
        format="serial-camera-1",
        scope="synthetic",
        task=a.task,
        parallel=opencv.verify(),
        machine=platform.machine(),
        python=platform.python_version(),
        numpy=np.__version__,
        environment={
            k: os.getenv(k)
            for k in (
                "VECLIB_MAXIMUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
            )
        },
        code=digest(Path(__file__).read_bytes()),
        **result,
    )
    blob = canonical(report) + b"\n"
    seal(a.out / "report.json", blob)
    print(digest(blob), result["observations"])


if __name__ == "__main__":
    main()
