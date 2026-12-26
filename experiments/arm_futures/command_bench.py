"""Time the path from decoded RGB-D and slide readings to a release selection."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from active_grasp import calibrate
from rover_replay.records import canonical, digest, seal
from . import bench, candidates as C, command_trial as T, continuous as P, trial


def cost(row, item, b, models, index):
    camera = calibrate.unpack(item)
    if digest(canonical(camera[0])) != row["capture"]:
        raise ValueError("timed on different camera data")
    plan, t = bench.time_call(lambda: C.propose(*camera, b))
    times = {k: np.array(t) for k in P.METHODS}
    if plan.source.proposed != row["proposal"]["proposed"]:
        raise ValueError("different pickup")
    if row["status"] != "selected":
        return times, {}, None
    # Restore only the observed departure readings. The solver is outside
    # every timed region and cannot provide any future state to the selectors.
    first, _ = trial.launch(item, plan.source)
    prefix = trial.prefix(first)
    if digest(canonical(prefix)) != row["prefix"]:
        raise ValueError("different actuator observations")
    obs, lift = bench.time_call(lambda: P.lift(plan, C.telemetry(prefix)))
    evidence, screen = bench.time_call(lambda: P.envelope(plan, camera, b))
    post = {}
    j = index % len(P.METHODS)
    request = np.array(row["marker_mm"])
    for k in P.METHODS[j:] + P.METHODS[:j]:
        result, duration = bench.time_call(
            lambda: P.choose(k, plan, obs, request, models, evidence)
        )
        expected = dict(row["choices"][k])
        del expected["index"]
        if expected != T.metadata(result):
            raise ValueError("timing changed chosen release")
        post[k] = np.add(lift, duration)
        times[k] += post[k]
        if k in P.FLEXIBLE:
            times[k] += screen
    return times, post, screen


def measure(rows, part, b, models, pilot):
    total, selected, post = ({k: [] for k in P.METHODS} for _ in range(3))
    evidence = []
    active = next((i for i, r in enumerate(rows) if r["status"] == "selected"), None)
    if active is None:
        raise ValueError("no timed release")
    cost(rows[active], T.fixture(part, active, pilot), b, models, 0)
    for i, row in enumerate(rows[: 6 if pilot else 30]):
        elapsed, after, screen = cost(row, T.fixture(part, i, pilot), b, models, i)
        if screen is not None:
            evidence.append(screen)
        for key in P.METHODS:
            total[key].append(elapsed[key])
            if after:
                selected[key].append(elapsed[key])
                post[key].append(after[key])

    def stats(items):
        return {k: bench.describe(v) if v else None for k, v in items.items()}

    return dict(
        all_starts=stats(total),
        to_release=stats(selected),
        post_lift=stats(post),
        extra_clearance=bench.describe(evidence) if evidence else None,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    trial.arguments(p)
    p.add_argument("policies", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.verify:
        p.error("host timings cannot be regenerated exactly")
    b, models = T.read(a)
    archives, groups = {}, {}
    for part in ("matched", "appearance"):
        rows, archives[part] = T.load(a.root, part, b, models, a.pilot)
        groups[part] = measure(rows, part, b, models, a.pilot)
        print(part, groups[part]["all_starts"]["inverse"], flush=True)
    doc = dict(
        format="continuous-release-timing-v1",
        scope="synthetic",
        pilot=a.pilot,
        models=models.key,
        archives=archives,
        groups=groups,
        quantiles=[0.5, 0.95],
        inverse_parameters=sum(
            p.numel() for net in models.inverse for p in net.parameters()
        ),
        search_evaluations=len(P.COARSE) + len(P.FINE),
    )
    seal(a.output, canonical(doc) + b"\n")


if __name__ == "__main__":
    main()
