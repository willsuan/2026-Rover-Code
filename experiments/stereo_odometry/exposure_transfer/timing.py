"""Counterbalanced stereo timings on short clips from the locked sections."""

from __future__ import annotations

import argparse
from pathlib import Path
import platform

import numpy as np

from rover_replay.records import canonical, digest
from ..trails import record, timing as previous
from ..window import timing as original
from . import capture, faults, reader


def order(i, reverse):
    start = i % len(reader.METHODS)
    names = reader.METHODS[start:] + reader.METHODS[:start]
    return names[::-1] if reverse else names


def sample(run):
    ns = run.times[1:].copy()
    if len(ns) != original.CLIP or min(ns) <= 0:
        raise ValueError("incomplete transfer clip")
    ns[0] += run.setup + run.times[0]
    return ns


def measure(frames, index):
    for method in reader.METHODS:
        capture.run(frames[:4], method)
    evidence = {}
    timings = []
    for reverse in (False, True):
        batch = {}
        for name in order(index, reverse):
            value = capture.run(frames, name)
            key = digest(canonical(value.evidence()))
            if evidence.setdefault(name, key) != key:
                raise ValueError("different timed output")
            batch[name] = sample(value)
        timings.append(batch)
    return dict(outputs=evidence, ns=timings)


def summarize(rows):
    values = {}
    for name in reader.METHODS:
        stats = []
        for rep in range(2):
            ns = np.array([r["ns"][rep][name] for r in rows])
            if ns.shape != (len(rows), original.CLIP) or len(rows) == 0:
                raise ValueError("wrong number of latency samples")
            ms = ns.ravel() * 1.0e-6
            stats.append(
                dict(
                    n=len(ms),
                    median_ms=float(np.median(ms)),
                    p95_ms=float(np.percentile(ms, 95)),
                    p99_ms=float(np.percentile(ms, 99)),
                    max_ms=float(ms.max()),
                    over100=int((ms > 100).sum()),
                )
            )
        values[name] = stats
    return values


def run(root, references, folder, out):
    parallel = previous.preflight()
    _, source = capture.inspect_split(root, references, folder, "eval")
    rows = []
    for section in faults.EVALUATE:
        route = record.route(section)
        n = route.last - route.first + 1
        for group, clip in enumerate(original.clips(route.frames(root), n)):
            for view in faults.VIEWS:
                frames = [
                    (
                        number,
                        stamp,
                        faults.apply(pair, section, number - route.first, view),
                    )
                    for number, stamp, pair in clip
                ]
                value = measure(frames, len(rows))
                rows.append(dict(section=section, clip=group, view=view, **value))
            print(f"{section:02d} clip {group + 1}", flush=True)
    if len(rows) != 4 * len(faults.EVALUATE) * len(faults.VIEWS):
        raise ValueError("incomplete transfer timing")
    return capture.write(
        out,
        dict(
            format="radiometry-latency-1",
            source=source,
            driver=digest(Path(__file__).read_bytes()),
            clips=digest(Path(original.__file__).read_bytes()),
            parallel=parallel,
            machine=platform.machine(),
            python=platform.python_version(),
            results=rows,
            summary=summarize(rows),
            per_view={
                v: summarize([r for r in rows if r["view"] == v]) for v in faults.VIEWS
            },
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "references", "folder", "out"):
        p.add_argument(name, type=Path)
    print(run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
