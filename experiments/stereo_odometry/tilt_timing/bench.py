"""Time the direction readers on matched inputs in two orders with exact output checks."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import platform

import numpy as np

from rover_replay.records import canonical, digest
from ..exposure_transfer import capture
from ..trails import timing
from . import study, validation


def stats(values):
    sample = np.asarray(values) * 1.0e-3
    if sample.min() <= 0.0:
        raise ValueError("nonpositive duration")
    return dict(
        n=len(sample),
        median_us=float(np.median(sample)),
        p95_us=float(np.percentile(sample, 95)),
        p99_us=float(np.percentile(sample, 99)),
        max_us=float(sample.max()),
    )


def benchmark(root, prior, bearings, folder, out, expected):
    parallel = timing.preflight()
    manifest = study.inspect(folder, expected)
    context = manifest["context"]
    _, models = validation.frozen(folder, context["selection"])
    sessions, key = study.cameras(root, prior, bearings, context["choice"])
    if key != context["camera"]:
        raise ValueError("different motion history")
    trials = [
        case
        for case in study.cases()
        if case[1] == "original" and case[-1] in ("clean", "combined")
    ]
    reports = []
    for reverse in (False, True):
        results = defaultdict(list)
        for case in trials:
            n, v, camera, fault = case
            print(reverse, n, camera, fault, flush=True)
            session = sessions[n, v, camera]
            packet, events = study.deliver(session, fault)
            entry, _ = study.load(
                folder, case, manifest["files"][study.path(folder, case).name]
            )
            if entry["identity"] != study.identity(
                case, context, session, packet, events
            ):
                raise ValueError("unmatched tilt timing input")
            order = study.FOCUS if not reverse else study.FOCUS[::-1]
            for method in order:
                value, times = study.predict(
                    session, packet, method, models, timed=True
                )
                if canonical(value) != canonical(entry["results"][method]):
                    raise ValueError("different timed forecast")
                results[method].extend(times)
        reports.append({name: stats(times) for name, times in results.items()})
    return capture.write(
        out,
        dict(
            format="tilt-latency-1",
            forecasts=expected,
            parallel=parallel,
            platform=platform.machine(),
            python=platform.python_version(),
            driver=digest(Path(__file__).read_bytes()),
            measurements=reports,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "bearings", "folder", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--expected", required=True)
    print(benchmark(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
