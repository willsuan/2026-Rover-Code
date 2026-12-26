"""Interleave complete single-observer checks and charge source preparation."""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2 as cv
import numpy as np

from grip_recourse.bench import timed, describe
from optical_release.reader import save
from rover_replay.records import canonical, digest, parse

from . import audit, reader as R, depth as D


def compare(previous, receipt, window, feedback, models, bank, expected, n):
    ready = D.Source.prepare(previous, receipt)

    def prepare():
        return D.Source.prepare(previous, receipt)

    def warm():
        return R.assess(ready, receipt, window, feedback, models, bank)

    def cold():
        return R.assess(previous, receipt, window, feedback, models, bank)

    def original():
        return R.S.assess(previous, window, feedback, models, bank)

    methods = (prepare, warm, cold, original)
    times = {f.__name__: [] for f in methods}
    for it in range(n + 1):
        j = it % len(methods)
        for method in methods[j:] + methods[:j]:
            record, duration = timed(method)
            if method is prepare:
                if ready is not None:
                    audit.checked(ready.clouds, record.clouds)
                elif record is not None:
                    raise ValueError("missing source produced a cloud")
            else:
                R.S.verify(record, expected)
            if it:
                times[method.__name__].append(duration)
    charged = np.add(times["warm"], times["prepare"]) if ready else times["warm"]
    times["charged"] = charged
    baseline = np.asarray(times["original"])
    gaps = {}
    for name in ("warm", "cold", "charged"):
        savings = (baseline - times[name])[:, 0]
        gaps[name] = dict(
            lower_cpu=int((savings > 0).sum()),
            median_saved_cpu_ms=float(np.median(savings)),
        )
    return dict(
        result_sha256=digest(canonical(R.S.expected(expected))),
        times={k: describe(v) for k, v in times.items()},
        paired=gaps,
    )


def run(root, model, pilot, n):
    models, receipt = R.S.Y.load_model(model, pilot)
    bank = R.S.rotation.Bank.build(cache=False)
    raw = (root / "index.json").read_bytes()
    doc = parse(raw)
    readings = {}
    seen = set()
    missing = False
    for entry in doc["episodes"]:
        raw_episode = (root / entry["file"]).read_bytes()
        episode = parse(raw_episode)
        if (
            digest(raw_episode) != entry["sha256"]
            or episode["model_sha256"] != receipt
            or episode["pilot"] is not pilot
        ):
            raise ValueError("unexpected timing episode")
        for key, view in episode["observations"].items():
            signature = view["static_sha256"]
            if signature in seen:
                continue
            seen.add(signature)
            prior = root / view["before_folder"] if view["before_folder"] else None
            path = root / view["capture_folder"]
            binding, before, previous, window, feedback = R.load(
                prior, path, episode["marker_world_mm"]
            )
            if binding != signature:
                raise ValueError("unmatched timing observation")
            name = entry["id"] + "-" + key
            readings[name] = compare(
                previous, before, window, feedback, models, bank, view["result"], n
            )
            if key == "common" and previous is not None and not missing:
                # A software unavailability control on the already decoded
                # input. Do not reuse an earlier map in this variant.
                original = window.evaluate(feedback)
                check = R.S.Y.compare(None, window, original, models)
                readings[name + "-no-history"] = compare(
                    None, None, window, feedback, models, bank, check, n
                )
                missing = True
    return dict(
        format="surface-runtime-observer-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        source=digest(raw),
        model=receipt,
        repeats=n,
        measurements=readings,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("demo", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--model", type=Path, default=Path(R.S.__file__).with_name("model.json")
    )
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    data = run(a.demo, a.model, a.pilot, 2 if a.quick else 12)
    print(save(a.output, canonical(data) + b"\n", False))


if __name__ == "__main__":
    main()
