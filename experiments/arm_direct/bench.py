"""Time camera-only planning and prior pipelines from identical decoded images."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from active_grasp import summary
from arm_futures import bench
from rover_replay.records import canonical, digest, seal

from . import study as S

PRIOR = ("analytic", "latent", "inverse")


def compare(row, views, b, i):
    ref = row["reference"]
    if digest(canonical(views[0])) != ref["capture"]:
        raise ValueError("mismatched timing source")
    q = np.array(ref["marker_mm"])
    times = {}

    def fast():
        plan, prep = bench.time_call(lambda: S.E.observe(*views, b.short))
        times["short_preparation"] = np.array(prep)
        methods = S.R.MODES
        j = i % len(methods)
        for k in methods[j:] + methods[:j]:
            times[k] = np.array(prep)
            if plan.bank:
                selected, duration = bench.time_call(
                    lambda: S.R.choose(plan, q, b.short.model, k)
                )
                info = row["observed"][k]
                if (
                    dict(
                        **selected.record(),
                        landing=list(selected.release.landing.offset_m),
                        turn=selected.release.landing.turn_rad,
                    )
                    != info
                ):
                    raise ValueError("different camera command during timing")
                times[k] += duration
                times["choose_" + k] = duration

    def original():
        plan, prepare = bench.time_call(lambda: S.T.C.propose(*views, b.short))
        base = np.array(prepare)
        times["prior_preparation"] = base.copy()
        if ref["status"] == "selected":
            # The stored history contains only the pre-departure actuator fields.
            history = np.asarray(ref["history"], np.float32)
            obs, telemetry = bench.time_call(lambda: S.P.lift(plan, history))
            evidence, clearance = bench.time_call(
                lambda: S.P.envelope(plan, views, b.short)
            )
            base += np.add(telemetry, clearance)
            times["prior_clearance"] = clearance
        j = i % len(PRIOR)
        for k in PRIOR[j:] + PRIOR[:j]:
            name = "prior_" + k
            times[name] = base.copy()
            if ref["status"] == "selected":
                option, duration = bench.time_call(
                    lambda: S.P.choose(k, plan, obs, q, b.original, evidence)
                )
                expected = dict(ref["choices"][k])
                del expected["index"]
                if S.T.metadata(option) != expected:
                    raise ValueError("different original command during timing")
                times[name] += duration
                times["choose_" + name] = duration

    for pipeline in (fast, original) if i % 2 else (original, fast):
        pipeline()
    return times


def measure(rows, part, b, pilot):
    records = []
    active = next(
        i for i, r in enumerate(rows) if r["reference"]["status"] == "selected"
    )

    def one(i):
        views = S.calibrate.unpack(S.fixture(part, i, pilot))
        return compare(rows[i], views, b, i)

    one(active)
    for i in range(6 if pilot else 30):
        records.append(one(i))
    keys = {key for values in records for key in values}
    contrasts = {}
    for k in PRIOR:
        x = np.array([v["projected"] - v["prior_" + k] for v in records])
        contrasts[k] = {
            field: summary.estimate(x[:, i], percent=False)
            for i, field in enumerate(("cpu_ms", "wall_ms"))
        }
    return dict(
        starts=len(records),
        times={
            k: bench.describe([r[k] for r in records if k in r]) for k in sorted(keys)
        },
        projected_minus_prior=contrasts,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    S.arguments(p)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.verify:
        p.error("benchmark timings vary")
    readers = S.Readers.load()
    groups, archives = {}, {}
    for part in ("matched", "appearance"):
        rows, archives[part] = S.load(a.root, part, readers, a.pilot)
        groups[part] = measure(rows, part, readers, a.pilot)
        print(part, groups[part]["times"]["projected"], flush=True)
    doc = dict(
        format="camera-projection-timing-v1",
        scope="synthetic",
        approval=False,
        pilot=a.pilot,
        quantiles=[0.5, 0.95],
        groups=groups,
        archives=archives,
        source=digest(Path(__file__).read_bytes()),
    )
    seal(a.output, canonical(doc) + b"\n")


if __name__ == "__main__":
    main()
