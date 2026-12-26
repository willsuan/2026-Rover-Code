"""Audit complete optical reviews against regenerated nominal depth windows."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import cv2 as cv
import numpy as np
from active_grasp.summary import estimate
from grip_recourse.bench import timed, describe
from rover_replay.records import canonical, digest
from static_witness import trial as T

from . import audit as A, search as U


METHODS = ("original", "prefix", "cached", "pair", "pair_cached")
COMPARISONS = (
    ("prefix", "pair"),
    ("cached", "pair_cached"),
    ("cached", "pair"),
    ("original", "pair_cached"),
)


def build():
    banks, costs = {}, {}
    for key in ("prefix", "cached"):
        bank, dt = timed(lambda: U.B.Bank.build(cache=key == "cached"))
        banks[key] = bank
        costs[key] = dict(
            bytes=bank.bytes,
            maps=sum(e is not None for e in bank.maps),
            cpu_ms=float(dt[0]),
            wall_ms=float(dt[1]),
        )
    return banks, costs


def measure(inputs, banks, name):
    if name == "original":
        engine = None
    elif name in banks:
        engine = banks[name]
    elif name in ("pair", "pair_cached"):
        engine = U.Burst(banks["prefix" if name == "pair" else "cached"])
    else:
        raise ValueError("unknown optical reviewer")
    return A.review(inputs, engine)


def compare(inputs, banks, index):
    shift = index % len(METHODS)
    values, times = {}, {}
    for name in METHODS[shift:] + METHODS[:shift]:
        values[name], dt = timed(lambda: measure(inputs, banks, name))
        times[name] = dt.tolist()
    reference = values["original"]
    for v in values.values():
        A.equal(v, reference)
    checked = A.audit(inputs, banks.values(), reference)
    trial = reference["review"]
    summary = dict(
        depth=T.G.fingerprint(inputs[1]),
        cameras=digest(canonical(inputs[0])),
        state=reference["state"],
        status=trial["view"]["status"],
        radius_mm=trial["radius_mm"],
        distance_mm=trial["distance_mm"],
        receipt=digest(canonical(reference)),
        **checked,
    )
    return reference, summary, times


def prepare(part, row, models, profile, pilot):
    """Reconstruct only the measured inputs used by the optical reviewer."""
    item = T.G.scene(part, row["index"], pilot)
    plan, choice, views = T.O.approach(item, models.prior)
    read = row["measurements"][T.S.RAW]
    if digest(canonical(plan)) != row["receipt"]:
        raise ValueError("changed source plan")
    if not choice or item.label != "pick":
        if read is not None:
            raise ValueError("changed transfer availability")
        return None
    run, _ = T.F.launch(item, choice)
    obs = T.G.prior.follow(run, item.seed)
    if (
        read is None
        or digest(canonical(run.result)) != read["transfer"]
        or obs.timestamps() != read["timestamps"]
    ):
        raise ValueError("changed physical record")
    if len(obs.window) != 5:
        if read["view"] is not None:
            raise ValueError("changed terminal exposure")
        return None
    eyes = views[0]["cameras"]
    depth = T.G.rays.expose(run.sim, obs.window, eyes, item.seed, item.style)
    cameras = T.survey.reported(eyes, None, item.seed, "nominal")
    slides = T.O.gripper(run.result.get("trace", ()), obs)
    if (
        T.G.fingerprint(depth) != read["depth"]
        or digest(canonical(cameras)) != read["calibration"]
        or slides != read["slides"]
    ):
        raise ValueError("different optical input from the original study")
    return cameras, depth, slides, plan["marker_mm"], profile


def verify_prior(reference, row):
    read = row["measurements"][T.S.RAW]
    # Drop only the original study's additional top and single-eye controls.
    view = read["view"]
    expected = dict(
        view,
        observations={k: view["observations"][k] for k in ("first", "second", "pair")},
        estimates=dict(paired=view["estimates"]["paired"]),
    )
    A.equal(reference["review"]["view"], expected)
    if reference["review"]["closed_then_open"] != read["jaw"]:
        raise ValueError("changed gripper evidence")


def timings(samples):
    if not samples:
        return None
    arrays = {k: np.array([row["times"][k] for row in samples]) for k in METHODS}
    summary = {k: describe(array) for k, array in arrays.items()}
    savings = {}
    for older, newer in COMPARISONS:
        diff = arrays[older] - arrays[newer]
        savings[older + "_to_" + newer] = {
            clock: estimate(diff[:, i], percent=False)
            for i, clock in enumerate(("cpu_ms", "wall_ms"))
        }
    return dict(times=summary, saved=savings, samples=samples)


def totals(records, case):
    cases = [r["observed"][case] for r in records if case in r["observed"]]
    trials = [r for r in cases if r["reduction"] is not None]
    summary = dict(
        n=len(cases),
        reduced=len(trials),
        status=dict(Counter(v["status"] for v in cases)),
        states=dict(Counter(v["state"] for v in cases)),
        false=sum(
            r["observed"][case]["state"] == "confirmed" and not r["events"]["within_5"]
            for r in records
            if case in r["observed"]
        ),
    )
    if trials:
        metrics = [r["reduction"] for r in trials]
        naive = [r["mean"] for r in trials]
        gaps = [m["omitted_margin"] for m in metrics if m["omitted_margin"] is not None]
        counts = np.array([m["kept"] for m in metrics])
        summary.update(
            scores=sum(m["scores"] for m in metrics),
            different=sum(m["different"] for m in metrics),
            max_error=max(m["max_error"] for m in metrics),
            min_omitted_margin=min(gaps) if gaps else None,
            kept=np.quantile(counts, [0, 0.5, 0.95, 1]).tolist(),
            retained=int(counts.sum()),
            coarse_changed=sum(m["seed"] != m["winner"] for m in metrics),
            mean={k: sum(v[k] for v in naive) for k in naive[0] if k != "gap_error"},
            worst_gap=max(v["gap_error"] for v in naive),
        )
    return summary


def group(part, rows, models, profile, pilot, banks):
    records, samples = [], []
    stress = 1 if pilot else 8
    for i, row in enumerate(rows):
        inputs = prepare(part, row, models, profile, pilot)
        observed = {}
        if inputs is not None:
            step = len(samples)
            if not samples:
                for name in METHODS:
                    measure(inputs, banks, name)
            ref, observed["nominal"], dt = compare(inputs, banks, step)
            verify_prior(ref, row)
            samples.append(dict(index=i, times=dt))
            if step < stress:
                for tag in T.O.ALTERED:
                    scene = T.O.altered(*inputs[:2], row["scene"]["seed"], tag)
                    _, observed[tag], _ = compare((*scene, *inputs[2:]), banks, step)
        flags = T.O.events(row, T.S.RAW)
        if flags["observed"] != bool(observed):
            raise ValueError("changed observation coverage")
        records.append(
            dict(
                index=i,
                prior=digest(canonical(row)),
                events=flags,
                observed=observed,
            )
        )
        if (i + 1) % 16 == 0:
            print(part, i + 1, len(rows), len(samples), flush=True)
    report = dict(
        starts=len(records),
        events={k: sum(int(r["events"][k]) for r in records) for k in T.O.EVENTS},
        cases={k: totals(records, k) for k in ("nominal", *T.O.ALTERED)},
        records=records,
    )
    return report, timings(samples)


def run(args):
    models = T.Inputs.load(args.model, args.pilot)
    profile = A.R.issued()
    banks, startup = build()
    groups, times = {}, {}
    for part in T.G.TEST:
        rows, receipt = T.load(args.root, part, models, args.pilot)
        data, times[part] = group(part, rows, models, profile, args.pilot, banks)
        groups[part] = dict(previous=receipt, **data)
        print(part, data["cases"]["nominal"], flush=True)
    report = dict(
        format="pair-runtime-equality-v1",
        scope="synthetic",
        approval=False,
        pilot=args.pilot,
        groups=groups,
        profile=A.R.PROFILE,
        pad=U.PAD,
        model=models.model_sha256,
        methods=list(METHODS),
        code=T.G.code(T, T.G, U, U.B, A, A.Q, A.P, A.R, A.Q.D, A.Q.refine),
        generator=digest(Path(__file__).read_bytes()),
        numpy=np.__version__,
        opencv=cv.__version__,
        cached=startup["cached"]["maps"],
    )
    key = A.R.save(
        args.output / "equality.json", canonical(report) + b"\n", args.verify
    )
    print(key)
    if not args.verify:
        clocks = dict(
            format="pair-runtime-clocks-v1",
            scope="synthetic",
            approval=False,
            pilot=args.pilot,
            startup=startup,
            groups=times,
            equality=key,
        )
        print(A.R.save(args.output / "timing.json", canonical(clocks) + b"\n", False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    T.arguments(p)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    cv.setNumThreads(1)
    run(args)


if __name__ == "__main__":
    main()
