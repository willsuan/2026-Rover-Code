"""Score supported distance before the nearest rise, drop or missing floor."""

from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import asdict
import math
from pathlib import Path
import time

import numpy as np
from rover_replay.ground import Cell, Footprint, GroundView, Mount, RES, MID, ROWS
from rover_replay.ground_trial import CASES, scenario, capture
from rover_replay.records import Profile, canonical, digest, seal

CLEAR = ("flat", "ramp", "cross", "outside")
EDGES = ("rise", "curb", "drop", "trench", "gap")
TARGET = 1.4
BODY = Footprint()


def untrimmed(patch):
    """Reproduce the first distance rule for an auditable counterexample."""
    if patch.reason:
        return 0.0
    near = math.floor(BODY.front / RES + 1e-8)
    radius = math.ceil((BODY.half_width + 0.13) / RES - 0.5)
    grid = patch.grid[near:, MID - radius : MID + radius + 1]
    stops = np.flatnonzero(np.any(grid != Cell.SUPPORT, axis=1))
    end = near + int(stops[0]) if stops.size else ROWS
    return max(0.0, end * RES - BODY.front - 0.035)


def summarize(rows):
    def describe(group):
        out = dict(
            scenes=len(group),
            reasons=dict(Counter(r["reason"] or "estimate" for r in group)),
        )
        for key in ("fixed", "untrimmed", "adapted"):
            clear = [r[key] >= TARGET for r in group]
            excess = [
                r[key] - r["first_edge"] for r in group if r["first_edge"] is not None
            ]
            out[key] = dict(
                through_target=sum(clear),
                overrun=sum(v > 1e-6 for v in excess),
                max_overrun_m=max([0.0] + excess),
            )
        return out

    result = {k: describe([r for r in rows if r["case"] == k]) for k in CASES}
    for tag, cases in (
        ("passable", CLEAR),
        ("edges", EDGES),
        ("unqualified", ("blank", "excess")),
    ):
        result[tag] = describe([r for r in rows if r["case"] in cases])
    effect = np.array(
        [
            (r["adapted"] >= TARGET) - (r["fixed"] >= TARGET)
            for r in rows
            if r["case"] in CLEAR
        ],
        float,
    )
    effect = effect.reshape(-1, len(CLEAR)).mean(axis=1)
    draws = (
        np.random.default_rng(85882).choice(effect, (10000, len(effect))).mean(axis=1)
    )
    result["passable"]["paired_fraction"] = [
        float(effect.mean()),
        *np.quantile(draws, [0.025, 0.975]).tolist(),
    ]
    for metric in ("fixed_ns", "adapted_ns"):
        result[metric] = (
            np.percentile([r[metric] for r in rows], [50, 95, 99, 100])
            .astype(int)
            .tolist()
        )
    return result


def evaluate(seed, count):
    if type(count) is not int or not 1 <= count <= 1000:
        raise ValueError("count")
    profile = Profile.read()
    mount = Mount()
    rows = []
    examples = []
    rng = np.random.default_rng(9413)
    for j in range(count):
        for case in CASES:
            spec = scenario(seed + j, case)
            f = capture(mount, spec)
            patches = {}
            times = {}
            for tag in rng.permutation(["fixed", "adapted"]).tolist():
                sensor = GroundView(mount, 1, profile, adaptive=tag == "adapted")
                start = time.perf_counter_ns()
                p = sensor.consume(1030, f)
                times[tag + "_ns"] = time.perf_counter_ns() - start
                patches[tag] = p
            p = patches["adapted"]
            step = spec.feature or spec.gap
            truth = step.start - BODY.front if case in EDGES else None
            record = dict(
                seed=spec.seed,
                case=case,
                first_edge=truth,
                reason=p.reason,
                slope=spec.slope,
                cross=spec.cross,
                plane=p.plane,
                points=p.points,
                fixed=patches["fixed"].forward(BODY),
                untrimmed=untrimmed(p),
                adapted=p.forward(BODY),
                grid_sha256=digest(p.cells),
                **times,
            )
            rows.append(record)
            if j == 0:
                examples.append(
                    dict(
                        scene=asdict(spec),
                        case=case,
                        patch=p.grid.tolist(),
                        initial=patches["fixed"].grid.tolist(),
                    )
                )
    return dict(
        scope="synthetic-forward-coverage",
        seed=seed,
        setups=count,
        target_m=TARGET,
        mount=asdict(mount),
        body=asdict(BODY),
        numpy=np.__version__,
        summary=summarize(rows),
        rows=rows,
        examples=examples,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=78428)
    p.add_argument("--count", type=int, default=5)
    a = p.parse_args()
    report = evaluate(a.seed, a.count)
    seal(a.output, canonical(report) + b"\n")
    for k, v in report["summary"].items():
        print(k, v)
