"""Time static-depth corroboration on decoded, independently checked replay inputs."""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2 as cv
from grip_recourse.bench import timed, describe
from optical_release.reader import save
from rover_replay.records import canonical, digest, parse
from servo_witness import bench as baseline
from . import reader as Y, evidence as E, single


def measure(root, episode, view, models, repeat):
    capture = root / view["capture_folder"]
    prior = root / view["before_folder"] if view["before_folder"] else None
    _, old, window, feedback = Y.load(prior, capture, episode["marker_world_mm"])
    expected = view["result"]
    reference = window.evaluate(feedback)
    if canonical(reference) != canonical(expected["reference"]):
        raise ValueError("different independent decision")
    cache = E.clouds(*old, 9) if old else None

    def cached():
        return Y.compare(old, window, reference, models, cache)

    def both():
        return Y.compare(old, window, reference, models)

    def combined():
        # Avoid the per-window cache when timing the optical review.
        window.cache.clear()
        result = window.evaluate(feedback)
        return Y.compare(old, window, result, models)

    bank = single.rotation.Bank.build(cache=False)

    def history():
        return baseline.select(window, feedback, "prefix", bank)

    def screened():
        return single.assess(old, window, feedback, models, bank)

    methods = (cached, both, combined, history, screened)
    rows = {k.__name__: [] for k in methods}
    for j in range(repeat + 1):
        i = j % len(methods)
        for method in methods[i:] + methods[:i]:
            result, t = timed(method)
            if method is history:
                baseline.verify(result, reference, "prefix")
            elif method is screened:
                single.verify(result, expected)
            elif canonical(result) != canonical(expected):
                raise ValueError("timing path changed a measurement")
            if j:
                rows[method.__name__].append(t)
    return {k: describe(v) for k, v in rows.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("demo", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", type=Path, default=Path(__file__).with_name("model.json"))
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    models, receipt = Y.load_model(a.model, a.pilot)
    cases = {}
    summary = parse((a.demo / "index.json").read_bytes())
    for entry in summary["episodes"]:
        raw = (a.demo / entry["file"]).read_bytes()
        episode = parse(raw)
        if digest(raw) != entry["sha256"] or episode["model_sha256"] != receipt:
            raise ValueError("different reference episode")
        cases[entry["id"]] = {
            k: measure(a.demo, episode, v, models, 2 if a.quick else 12)
            for k, v in episode["observations"].items()
        }
    results = dict(
        format="static-depth-timing-v1",
        scope="synthetic",
        approval=False,
        model_sha256=receipt,
        pilot=a.pilot,
        quick=a.quick,
        times=cases,
    )
    print(save(a.output, canonical(results) + b"\n", False))


if __name__ == "__main__":
    main()
