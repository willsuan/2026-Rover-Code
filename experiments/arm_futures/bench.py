"""Warm CPU decision timing. Excludes simulation, data generation and fitting."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter_ns, process_time_ns
import cv2 as cv
import numpy as np

from active_grasp import calibrate, precise
from rover_replay.records import canonical, seal
from . import candidates as C, decide, learn, models as M, trial


def time_call(f):
    wall = perf_counter_ns()
    cpu = process_time_ns()
    y = f()
    return y, [(process_time_ns() - cpu) / 1.0e6, (perf_counter_ns() - wall) / 1.0e6]


def describe(samples):
    values = np.quantile(samples, [0.5, 0.95], axis=0)
    return dict(
        n=len(samples), cpu_ms=values[:, 0].tolist(), wall_ms=values[:, 1].tolist()
    )


def benchmark(b, root, policies, pilot):
    dataset = learn.Dataset.read(root, "matched", b, pilot)
    x = dataset.observations
    goals = M.requested(x.state)
    active = np.flatnonzero(x.mask.sum(1).numpy() >= 2)
    if not len(active):
        raise ValueError("no multiple releases for timing")
    keys = (
        "geometry",
        "ridge",
        "direct",
        "latent",
        "residual",
        "latent_single",
        "direct_single",
        "residual_single",
        "distilled",
    )
    data = {k: [] for k in keys}
    for i, index in enumerate(np.resize(active, 18 if pilot else 135)):
        obs = x.select(slice(index, index + 1))
        goal = goals[index : index + 1, i % len(M.MARKERS) : i % len(M.MARKERS) + 1]
        for k in keys[i % len(keys) :] + keys[: i % len(keys)]:
            action, t = time_call(lambda: decide.select(policies, k, obs, goal))
            if not obs.mask[0, int(action.item())]:
                raise ValueError("unavailable timed release")
            if i >= 9:
                data[k].append(t)
    screen = []
    placed = []
    for i in range(5 if pilot else 25):
        item = trial.fixture("matched", i, pilot)
        inputs = calibrate.unpack(item)

        def original():
            return precise.inspect(*inputs, b.bundle, b.thresholds, b.offsets).choices[
                "placed"
            ]

        if i % 2:
            source, t0 = time_call(original)
        decision, t = time_call(lambda: C.propose(*inputs, b))
        if not i % 2:
            source, t0 = time_call(original)
        if (
            decision.source != source
            or decision.source.proposed != dataset.rows[i]["proposal"]["proposed"]
            or len(decision.bank) != dataset.rows[i]["candidates"]
        ):
            raise ValueError("different timed decision")
        if i:
            screen.append(t)
            placed.append(t0)
    return dict(
        format="paired-release-timing-v1",
        scope="synthetic",
        pilot=pilot,
        policies=policies.key,
        archive=dataset.key,
        quantiles=[0.5, 0.95],
        parameters={
            k: sum(p.numel() for net in members for p in net.parameters())
            for k, members in policies.models.items()
        },
        ridge_coefficients=policies.ridge.numel(),
        distinct_multiple_starts=len(active),
        ranking={k: describe(v) for k, v in data.items()},
        measured_release=describe(placed),
        screen_and_candidates=describe(screen),
        paired_increment=describe(np.subtract(screen, placed)),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("thresholds", type=Path)
    p.add_argument("offsets", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("policies", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    learn.configure()
    b = trial.readers(a)
    cv.setNumThreads(0)
    policies = learn.Policies.read(a.policies, b.key, a.pilot)
    doc = benchmark(b, a.root, policies, a.pilot)
    seal(a.output, canonical(doc) + b"\n")
    print(doc["ranking"], doc["screen_and_candidates"])


if __name__ == "__main__":
    main()
