"""Descriptive wall time of the two frozen angular updates on complete streams."""

from __future__ import annotations

import argparse
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np

from rover_replay.records import digest
from .. import attitude, aiding
from ..centres import recording
from ..exposure_transfer import capture
from ..path_fit import study as camera
from ..sky import methods, observations, estimator, sun
from ..trails import record, timing
from . import arrivals, study

SCENARIOS = ("clean", "transport", "combined", "no_vectors")
READERS = ("anchored", "steady")


def sample(session, reader, packets, reference):
    for warmup in (True, False):
        begin = perf_counter_ns()
        if reader == "steady":
            observer = estimator.Filter(
                session.stamps[0],
                session.initial,
                sun.DEVON,
                methods.CANDIDATES[reader],
            )
        elif reader == "anchored":
            observer = attitude.Attitude(
                session.stamps[0], session.initial, aiding.LATITUDE, sun_gain=0.075
            )
        else:
            raise ValueError("unknown observer")
        setup = perf_counter_ns() - begin
        times, turns = [], []
        for t, delta, events in zip(
            session.stamps[1:], session.turns, packets, strict=True
        ):
            begin = perf_counter_ns()
            output = observer.step(t, delta, events)
            times.append(perf_counter_ns() - begin)
            turns.append(output)
            if warmup and len(turns) >= 16:
                break
    times[0] += setup
    if (
        dict(observer.counts) != reference["counts"]
        or min(times) <= 0
        or methods.path(session.initial, turns) != reference["path"]
    ):
        raise ValueError("different timed direction result")
    return times


def summary(records):
    table = {}
    for reader in READERS:
        table[reader] = []
        for order in range(2):
            us = np.concatenate([s[order][reader] for s in records]) * 1e-3
            table[reader].append(
                dict(
                    n=len(us),
                    median_us=float(np.median(us)),
                    p95_us=float(np.percentile(us, 95)),
                    p99_us=float(np.percentile(us, 99)),
                    max_us=float(us.max()),
                )
            )
    return table


def run(root, prior, reduced, fit, folder, out, expected):
    parallel = timing.preflight()
    manifest = study.inspect(folder, expected)
    context = manifest["context"]
    _, histories, source = camera.gather(
        root, prior, fit, "eval", context["fit"], verify=True
    )
    if source != context["source"]:
        raise ValueError("different pose stream")
    batches = []
    for n in recording.EVALUATION:
        base = observations.open_session(root, reduced, record.route(n), "reduced")
        for view in ("original", "asymmetric"):
            for model in ("factory", "scalar"):
                trial = study.session(base, histories[n, view][model])
                for fault in SCENARIOS:
                    case = n, view, model, fault
                    expected_row = study.load(folder, manifest, case)["result"][
                        "estimates"
                    ]
                    packets = (
                        tuple(() for _ in trial.turns)
                        if fault == "no_vectors"
                        else arrivals.schedule(trial, fault).batches
                    )
                    batches.append(
                        [
                            {
                                k: sample(trial, k, packets, expected_row[k])
                                for k in sequence
                            }
                            for sequence in (READERS, READERS[::-1])
                        ]
                    )
    return capture.write(
        out,
        dict(
            format="angle-timing-1",
            source=expected,
            code=digest(Path(__file__).read_bytes()),
            parallel=parallel,
            machine=platform.machine(),
            python=platform.python_version(),
            summary=summary(batches),
            by_fault={
                f: summary(batches[i :: len(SCENARIOS)])
                for i, f in enumerate(SCENARIOS)
            },
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "reduced", "fit", "folder", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--expected", required=True, help="forecast manifest SHA-256")
    print(run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
