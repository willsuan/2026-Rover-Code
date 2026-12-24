"""Run five exact command histories and identify the delayed impact."""

from __future__ import annotations

import argparse
import json

import mujoco as mj
import numpy as np
from rover_dynamics.run import PERIOD_MS

from .inputs import load, SHA256
from .recorder import replay, describe


def demonstrate(*, strict=False):
    drive = load()
    model, original = replay(drive, len(drive.commands) * PERIOD_MS)
    alarms = drive.warnings(original.trace.pose)
    if alarms != {"linear": 3800, "reach": 4800}:
        raise RuntimeError("warning decision changed")
    results = {}
    for name, case in drive.cases.items():
        ms = case["cut_ms"]
        i = ms // PERIOD_MS
        if name == "original":
            log = original
        else:
            if ms != alarms[name.split("_")[0]] + (
                200 if name.endswith("_late") else 0
            ):
                raise RuntimeError("branch time")
            model, log = replay(drive, ms)
        for a, b, n in (
            (original.trace.qpos, log.trace.qpos, i + 1),
            (original.servo, log.servo, i),
            (original.contact.peak, log.contact.peak, i),
        ):
            if not np.array_equal(a[:n], b[:n]):
                raise RuntimeError("prefix mismatch")
        if log.trace.commands[i:].any():
            raise RuntimeError("unexpected demand")
        record = describe(model, log, drive.reference[-1], ms)
        match = record["trajectory"] == case["trajectory"]
        if strict and not match:
            raise RuntimeError("exact solver trace changed on " + name)
        results[name] = dict(record, exact=match)
    return dict(
        format="stop-example-1",
        scope="simulated",
        source=SHA256,
        solver=mj.mj_versionString(),
        alarms_ms=alarms,
        cases=results,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--verify",
        action="store_true",
        help="require the exact reference solver trajectories",
    )
    a = p.parse_args()
    print(json.dumps(demonstrate(strict=a.verify), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
