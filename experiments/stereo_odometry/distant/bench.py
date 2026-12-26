"""Replay the streaming update and match each emitted step to its sealed forecast."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np

from rover_replay.records import digest, parse
from ..centres import recording
from ..exposure_transfer import capture, reader
from ..trails import record, timing
from . import stream, study


def timed(frames, baseline, name, expected, info):
    condition = reader.Conditioner("adaptive")
    estimator = stream.Reader(name)
    counts = Counter()
    received = sha256()
    samples = []
    for i, (data, state, row, frame) in enumerate(
        zip(baseline["observations"], baseline["states"], expected, frames, strict=True)
    ):
        number, stamp, pair = frame
        received.update(memoryview(pair.left))
        received.update(memoryview(pair.right))
        images, actual = condition.prepare(pair)
        if actual != state or data["frame"] != number or data["stamp_us"] != stamp:
            raise ValueError("mismatched images or timestamps")
        delta = np.asarray(data["transform"], float) if data["accepted"] else None
        start = perf_counter_ns()
        out, decision = estimator.step(stamp, images, delta)
        elapsed = perf_counter_ns() - start
        result = None if out is None else out.tolist()
        if dict(data, transform=result) != row or elapsed <= 0:
            raise ValueError("changed online forecast")
        if decision is not None:
            counts[decision.reason] += 1
        if i:
            samples.append((decision is not None, elapsed))
    if received.hexdigest() != baseline["received"] or dict(counts) != info["causes"]:
        raise ValueError("changed image receipt or angle decisions")
    return samples


def stats(values):
    if not len(values):
        return None
    times = np.asarray(values, dtype=float) * 1e-6
    return dict(
        n=len(times),
        mean_ms=float(times.mean()),
        median_ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95)),
        p99_ms=float(np.percentile(times, 99)),
        max_ms=float(times.max()),
    )


def summary(samples):
    return dict(
        all=stats([t for _, t in samples]),
        anchor=stats([t for hit, t in samples if hit]),
        between=stats([t for hit, t in samples if not hit]),
    )


def benchmark(root, prior, folder, out, split, selection):
    parallel = timing.preflight()
    fixed = study.frozen(folder, selection)
    name = fixed["selection"]["primary"]
    _, outputs, key = study.gather(
        root, prior, folder, split, selection if split == "eval" else None, verify=True
    )
    manifest = parse((folder / f"{split}-forecasts.json").read_bytes())
    reports = []
    for order in (list(outputs), list(reversed(outputs))):
        events = []
        table = {}
        for n, v in order:
            case = f"{n:02d}-{v}"
            source, _ = recording.reference(root, prior, n, v)
            frames = capture.receive(record.route(n).frames(root), n, v)
            values = timed(
                frames,
                source,
                name,
                outputs[n, v][name],
                manifest["cases"][case]["updates"][name],
            )
            table[case] = summary(values)
            events.extend(values)
            print(case, len(values), flush=True)
        reports.append(dict(views=table, total=summary(events)))
    return capture.write(
        out,
        dict(
            format="distant-runtime-1",
            split=split,
            choice=selection,
            forecasts=key,
            code=digest(Path(__file__).read_bytes()),
            parallel=parallel,
            machine=platform.machine(),
            python=platform.python_version(),
            orders=reports,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "folder", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("split", choices=("dev", "eval"))
    p.add_argument("--selection", required=True)
    print(benchmark(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
