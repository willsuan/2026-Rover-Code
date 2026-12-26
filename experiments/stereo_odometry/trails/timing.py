"""Counterbalanced end-to-end camera updates on exactly the same pixels."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
from time import perf_counter_ns

import cv2
import numpy as np
from rover_replay.records import canonical, digest
from study_io import opencv
from .. import audit
from ..window import timing as earlier
from . import record as r


def preflight():
    for key in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        if os.environ.get(key) != "1":
            raise ValueError("limit " + key + " to one thread")
    return opencv.serial()


def run_clip(frames, method):
    cv2.setRNGSeed(86)
    start = perf_counter_ns()
    observer = r.reader(frames[0][-1].camera, method)
    setup = perf_counter_ns() - start
    costs = []
    rows = []
    for i, (number, stamp, view) in enumerate(frames):
        start = perf_counter_ns()
        a, b = getattr(observer, "attempts", 0), getattr(observer, "substitutions", 0)
        value = observer.update(i, stamp * 1000, view)
        row = r.observation(
            number,
            stamp,
            value,
            getattr(observer, "attempts", 0) - a,
            getattr(observer, "substitutions", 0) - b,
        )
        rows.append(row)
        costs.append(perf_counter_ns() - start)
    return dict(setup=setup, frames=costs), dict(
        output=digest(canonical(rows)),
        kept=sum(row["accepted"] for row in rows),
        recoveries=sum(row["recovery"] for row in rows),
        substituted=sum(row["replaced"] for row in rows),
    )


def paired(frames, order):
    if len(frames) != earlier.CLIP + 1 or order not in r.METHODS:
        raise ValueError("invalid measured block")
    sequence = r.METHODS if order == "reference" else r.METHODS[::-1]
    for name in sequence:
        run_clip(frames[:5], name)
    timing = {}
    agreement = {}
    for name in sequence:
        timing[name], agreement[name] = run_clip(frames, name)
    return agreement, timing


def summary(rows, *, count):
    if len(rows) != 4 * count:
        raise ValueError("incomplete timing")
    report = {}
    for name in r.METHODS:
        per_clip = []
        frame = []
        startup = []
        for row in rows:
            x = row[name]
            if len(x["frames"]) != 1 + earlier.CLIP or any(
                type(t) is not int or t <= 0 for t in [x["setup"], *x["frames"]]
            ):
                raise ValueError("invalid frame times")
            initial = x["setup"] + x["frames"][0]
            period = x["frames"][1:]
            # Include reader construction and first-frame storage in the first
            # measured interval of every 16-interval clip.
            period[0] += initial
            frame.extend(period)
            startup.append(initial)
            per_clip.append(sum(period))
        values = np.asarray(frame) * 1.0e-6
        report[name] = dict(
            setup_and_first_ms=audit.stats(np.asarray(startup) * 1.0e-6),
            interval_ms=audit.stats(values),
            whole_clip_ms=audit.stats(np.asarray(per_clip) * 1.0e-6),
            mean_ms=float(np.mean(values)),
            over_100ms=int(np.sum(np.asarray(frame) >= 100_000_000)),
            over_200ms=int(np.sum(np.asarray(frame) >= 200_000_000)),
        )
    ref = report["reference"]
    new = report["reduced"]
    change = 1.0 - new["interval_ms"]["median"] / ref["interval_ms"]["median"]
    criteria = dict(
        median=change >= 0.15,
        p95=new["interval_ms"]["p95"] < ref["interval_ms"]["p95"],
        deadline=new["over_100ms"] < ref["over_100ms"],
    )
    return dict(paths=report, median_reduction=change, criteria=criteria)


def run(root, output, clock, order, *, pilot=False, verify=False, progress=None):
    import _stereo_window as solver
    import _stereo_patch as stereo

    layout = preflight()
    sections = (22,) if pilot else r.ALL
    rows = []
    measurements = []
    sites = {}
    for n in sections:
        route = r.route(n)
        samples = []
        for i, frames in enumerate(
            earlier.clips(route.frames(root), route.last - route.first + 1)
        ):
            values, times = paired(frames, order)
            rows.append(
                dict(
                    section=n, first=frames[0][0], last=frames[-1][0], agreement=values
                )
            )
            samples.append(times)
            if progress:
                progress(n, i)
        sites[str(n)] = summary(samples, count=1)
        measurements.extend(samples)
    source = dict(
        format="stereo-trails-timing-1",
        sections=[r.identity(r.route(n)) for n in sections],
        pilot=pilot,
        clip=earlier.CLIP,
        kernel=r.capture.files(solver, stereo, earlier),
        driver=digest(Path(__file__).read_bytes()),
        records=rows,
    )
    key = r.write(output, canonical(source), verify)
    doc = dict(
        format="stereo-trails-elapsed-1",
        source=key,
        order=order,
        pilot=pilot,
        opencv=layout,
        processor=platform.machine(),
        python=platform.python_version(),
        numpy=np.__version__,
        overall=summary(measurements, count=len(sections)),
        sections=sites,
        ns=measurements,
    )
    return r.write(clock, canonical(doc))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("clock", type=Path)
    p.add_argument("order", choices=r.METHODS, help="method to run first on each clip")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args()), progress=lambda *args: print(*args, flush=True)))


if __name__ == "__main__":
    main()
