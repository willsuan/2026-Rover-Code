"""Recreate an inspectable short recording from the placeholder vehicle."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import numpy as np

from rover_dynamics import episodes as E
from rover_dynamics.observations import relative
from rover_replay import rate_stream as R
from rover_replay.records import canonical, digest, seal, natural
from . import tapes as T, signals as S

FAULTS = ("clean", "reversed", "side", "gap")


def acquire(part, index):
    n = 2048 if part == "test" else 1024
    if part not in ("test", *E.MATCHED):
        raise ValueError("unsupported fixture")
    natural(index, 0, n - 1)
    event = E.draw(T.FRESH, part, index)
    trace = E.simulate(event)
    # Match the frozen float storage and original 64-drive noise draw order.
    rate = trace.rates.astype("f4")
    twist = trace.twist.astype("f4")
    pose = trace.pose.astype("f4").astype(float)
    requests = trace.commands.astype("f4").astype(float)
    domain = E.SPLITS["reference" if part in E.MATCHED else part]
    offset = index // 64 * 64
    i = index - offset
    rng = np.random.default_rng([T.FRESH, domain, offset, 360341])
    bias = rng.normal(size=(64, 1, 7))[i] * S.OFFSET_STD
    zero = bias + rng.normal(size=(64, 1, 7))[i] * (S.RATE_STD / 10)
    noise = rng.normal(size=(64, E.TICKS + 1, 7))[i] * S.RATE_STD
    data = np.column_stack((rate, twist[:, 2])) + bias + noise
    # The original acquisition retained the sufficient statistic. Draw
    # compatible stationary samples conditional on that same measured zero.
    z = rng.normal(size=(R.ZERO, 7)) * S.RATE_STD
    stationary = z - z.mean(0) + zero
    actual = relative(pose[None, S.BLOCK :: S.BLOCK], pose[None, 0])[0]
    return requests, np.vstack((stationary, data)), actual


def make(part="compound", index=357, fault="clean", layout="six"):
    if (
        fault not in FAULTS
        or layout not in S.VISIBLE
        or (layout == "none" and fault in ("reversed", "side"))
    ):
        raise ValueError("unsupported rate example")
    requests, data, actual = acquire(part, index)
    if fault == "reversed":
        data[:, 5] *= -1
    elif fault == "side":
        data[:, 3:6] *= -1
    launch = R.Launch(
        f"virtual-{part}-{index}-{fault}-{layout}",
        "fixture-rates",
        "placeholder-v1",
        layout,
        1,
        100,
    )
    key = launch.key
    channels = R.LOCATIONS[layout]
    rows = []
    for i, v in enumerate(data):
        t = R.Stamp(1, launch.first_ms + i * R.TICK_MS, 1)
        u = (0.0, 0.0) if i <= R.ZERO else tuple(requests[i - R.ZERO - 1].tolist())
        row = R.Reading(
            key,
            channels,
            i,
            t,
            t.ms + 2,
            True,
            i <= R.ZERO,
            u,
            tuple(float(v[j]) for j in S.VISIBLE[layout]),
            float(v[-1]),
        )
        rows.append(asdict(row))
    ref = []
    for j, q in enumerate(actual):
        row = rows[R.ZERO + (j + 1) * R.BLOCK]
        ref.append(
            dict(
                taken_ms=row["taken"]["ms"],
                x_m=float(q[0]),
                y_m=float(q[1]),
                yaw_rad=float(q[2]),
                valid=True,
            )
        )
    if fault == "gap":
        del rows[R.ZERO + 15]
    recording = dict(
        format="synchronized-rates-1",
        origin="synthetic",
        axes="forward-left-up",
        units="ms-mps-radps",
        launch=asdict(launch),
        blocks=len(actual),
        readings=rows,
    )
    truth = dict(
        format="initial-body-poses-1",
        key=key,
        origin="synthetic",
        source="simulated-body",
        independent=True,
        readings=ref,
    )
    return recording, truth


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--part", choices=("test", *E.MATCHED), default="compound")
    p.add_argument("--index", type=int, default=357)
    p.add_argument("--fault", choices=FAULTS, default="clean")
    p.add_argument("--layout", choices=S.MODES, default="six")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    for label, v in zip(
        ("rates", "reference"), make(a.part, a.index, a.fault, a.layout), strict=True
    ):
        raw = canonical(v) + b"\n"
        f = a.out / (label + ".json")
        if a.verify:
            if f.read_bytes() != raw:
                raise ValueError("different synthetic rate fixture")
        else:
            seal(f, raw)
        print(label, digest(raw))


if __name__ == "__main__":
    main()
