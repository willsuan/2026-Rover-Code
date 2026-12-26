"""Time one registration decision and the decoded grasp pipeline on a host CPU."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
from rover_replay.records import canonical, digest, seal
from . import fixture as F, measure as M, plane, trial as T


def timed(call):
    start = process_time_ns(), perf_counter_ns()
    result = call()
    return result, np.array(
        [process_time_ns() - start[0], perf_counter_ns() - start[1]]
    ) * 1e-6


def measure(item, row, bundle):
    spec, rgb, z = T.camera.unpack(item)
    actual = spec["cameras"]
    cameras = F.reported(actual, item.seed, "common")
    images = F.pair(item.seed, "common", actual)
    if digest(canonical(spec)) != row["capture"]:
        raise ValueError("changed timing source")

    def register():
        _, fit = M.inspect(cameras, images)
        return T.changed(cameras, fit)

    choice, aux = timed(register)
    checks, ranges = timed(lambda: plane.check(cameras, z[:, :5]))
    elapsed = dict(markers=aux, depth=ranges, checks=aux + ranges)
    if choice.cameras is not None and plane.passed(checks):

        def grip():
            adjusted = F.replace_spec(spec, choice.cameras)
            result = T.P.inspect(
                adjusted,
                rgb,
                z,
                bundle.grip.bundle,
                bundle.grip.thresholds,
                bundle.grip.offsets,
            )
            return result.choices["placed"].reason

        outcome, duration = timed(grip)
        elapsed.update(grip=duration, total=aux + ranges + duration)
    else:
        outcome = choice.reason or "plane_rejected"
        elapsed["total"] = aux if choice.cameras is None else aux + ranges
    if outcome != row["outcomes"]["common_plane"]["outcome"]:
        raise ValueError("timing changed outcome")
    return elapsed, outcome


def describe(values):
    data = np.asarray(values)
    return dict(
        n=len(values),
        cpu_ms=np.quantile(data[:, 0], [0.5, 0.95]).tolist(),
        wall_ms=np.quantile(data[:, 1], [0.5, 0.95]).tolist(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    T.arguments(p)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.verify:
        p.error("host timings vary")
    bundle = T.readers(a)
    rows, identity = T.load(a.root, "target", bundle, a.pilot)
    logs = {}
    outcomes = Counter()
    measure(T.fixture("target", 0, a.pilot), rows[0], bundle)
    for i, row in enumerate(rows[: 4 if a.pilot else 36]):
        elapsed, reason = measure(T.fixture("target", i, a.pilot), row, bundle)
        for key, value in elapsed.items():
            logs.setdefault(key, []).append(value)
        outcomes[reason] += 1
    doc = dict(
        format="table-grasp-timing-v1",
        scope="synthetic",
        approval=False,
        pilot=a.pilot,
        archive=identity,
        source=digest(Path(__file__).read_bytes()),
        quantiles=[0.5, 0.95],
        times={k: describe(v) for k, v in logs.items()},
        outcomes=dict(outcomes),
    )
    print(doc["times"])
    seal(a.output, canonical(doc) + b"\n")


if __name__ == "__main__":
    main()
