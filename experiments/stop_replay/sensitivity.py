"""Scan control cut times and model changes on one selected command tape."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
import time

import mujoco as mj
import numpy as np

from rover_dynamics.run import PERIOD_MS
from rover_dynamics.convergence import REGIMES
from rover_replay.records import canonical, digest, seal
from .inputs import load, SHA256
from .recorder import Recorder, THRESHOLD_N

CUTS = tuple(range(3800, 5801, PERIOD_MS))


def variants(drive):
    s, m = drive.scene, drive.motor
    for k, settings in REGIMES.items():
        yield k, replace(s, **settings), m
    for sign, tag in ((-1, "minus"), (1, "plus")):
        p = s.patches[0]
        for item, dx in (("height", 0.005), ("y", 0.015), ("friction", 0.10)):
            new = replace(p, **{item: getattr(p, item) + dx * sign})
            yield item + "_" + tag, replace(s, patches=(new, *s.patches[1:])), m
        yield "payload_" + tag, replace(s, payload_kg=s.payload_kg + sign * 2), m
        yield "torque_" + tag, replace(s, torque_nm=s.torque_nm + sign * 2), m
        yield "delay_" + tag, s, replace(m, delay=tuple(x + sign for x in m.delay))
        yield (
            "response_" + tag,
            s,
            replace(m, response_s=tuple(x * (1 + 0.1 * sign) for x in m.response_s)),
        )


def outcome(prefix, model, tail, at):
    contact = tail.contact.describe(model)
    first = contact["first_ms"]
    if prefix is not None:
        first = prefix
    elif first is not None:
        first += at
    trace = tail.trace
    delta = np.diff(trace.pose[:, :2], axis=0)
    return dict(
        first_ms=first,
        peak_after_n=contact["peak_n"],
        part_after=contact["geometry"],
        travel_after_m=float(np.linalg.norm(delta, axis=1).sum()),
        end_pose=trace.pose[-1].tolist(),
        unsettled=bool(
            np.linalg.norm(trace.twist[-10:, :2], axis=1).max() > 0.025
            or abs(trace.twist[-10:, 2]).max() > 0.04
        ),
        key=tail.key,
    )


def scan(scene, motor, drive, cuts=CUTS):
    if (
        not cuts
        or any(
            type(t) is not int
            or t % PERIOD_MS
            or t <= 0
            or t >= len(drive.commands) * PERIOD_MS
            for t in cuts
        )
        or tuple(sorted(set(cuts))) != tuple(cuts)
    ):
        raise ValueError("cut times")
    rig = Recorder(scene, motor)
    trial = rig.fork().simulate(drive.commands)
    original = trial.contact.describe(rig.model)
    start = 0
    runs = []
    for ms in cuts:
        i = ms // PERIOD_MS
        prefix = rig.simulate(drive.commands[start:i])
        if not np.array_equal(
            prefix.trace.qpos, trial.trace.qpos[start : i + 1]
        ) or not np.array_equal(prefix.contact.peak, trial.contact.peak[start:i]):
            raise RuntimeError("prefix changed during branching")
        start = i
        # Endpoint solve at the cut is shared even when the next command differs.
        early = original["first_ms"]
        if early is not None and early >= ms:
            early = (
                int(trial.contact.times[:i][trial.contact.peak[:i] > THRESHOLD_N].min())
                if (trial.contact.peak[:i] > THRESHOLD_N).any()
                else None
            )
        branch = rig.fork().simulate(np.zeros_like(drive.commands[i:]))
        runs.append(dict(cut_ms=ms, **outcome(early, rig.model, branch, ms)))
    return dict(
        scene=asdict(scene),
        motor=asdict(motor),
        original=original,
        key=trial.key,
        runs=runs,
    )


def run(dt):
    drive = load()
    rows = {}
    t = time.perf_counter()
    for name, scene, motor in variants(drive):
        result = scan(replace(scene, step_ms=dt), motor, drive)
        rows[name] = result
        print(
            name,
            dt,
            sum(r["first_ms"] is not None for r in result["runs"]),
            round(time.perf_counter() - t, 2),
            flush=True,
        )
    return dict(
        format="stop-sensitivity-1",
        solver=mj.mj_versionString(),
        scope="one-selected-simulated-drive",
        source=SHA256,
        step_ms=dt,
        rows=rows,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("step_ms", type=int, choices=(1, 2, 4))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    raw = canonical(run(args.step_ms)) + b"\n"
    if args.verify:
        if args.path.read_bytes() != raw:
            raise ValueError("different sensitivity results")
    else:
        seal(args.path, raw)
    print(digest(raw))


if __name__ == "__main__":
    main()
