"""Open-loop sensitivity of the selected B/129 example to the simulated plant."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import mujoco
from rover_dynamics.run import Motor
from rover_replay.records import canonical, digest, seal
from stop_replay import sensitivity
from . import stop_example, stop_trial


def run(step, progress=None):
    fixture = stop_example.load()
    # Lock the archived observations, decisions and original command tape.
    alarms = stop_example.observe(fixture["sensors"])
    cuts = tuple(sorted(set(stop_trial.schedule(alarms).values())))
    if cuts != (3400, 3500, 3600, 3800):
        raise ValueError("different B/129 decision times")
    course, raw = stop_example.reconstruct(fixture["simulator"])
    tape = SimpleNamespace(
        scene=course.ground, motor=Motor(**course.motor), commands=raw["commands"]
    )
    rows = {}
    for name, scene, motor in sensitivity.variants(tape):
        result = sensitivity.scan(replace(scene, step_ms=step), motor, tape, cuts)
        if (
            step == 2
            and name == "baseline"
            and result["key"] != fixture["expected"]["reference"]
        ):
            raise ValueError("different baseline trace")
        rows[name] = result
        if progress:
            progress(name)
    if len(rows) != 18:
        raise ValueError("different sensitivity panel")
    return dict(
        format="swept-stop-sensitivity-1",
        scope="one-selected-synthetic-drive",
        source=stop_example.SHA256,
        solver=mujoco.mj_versionString(),
        step_ms=step,
        rows=rows,
        procedure=digest(Path(sensitivity.__file__).read_bytes()),
        script=digest(Path(__file__).read_bytes()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step_ms", type=int, choices=(1, 2, 4))
    p.add_argument("report", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    data = canonical(run(args.step_ms, lambda name: print(name, flush=True))) + b"\n"
    if args.verify:
        if data != args.report.read_bytes():
            raise ValueError("different stop sensitivity")
    else:
        seal(args.report, data)
    print(digest(data))


if __name__ == "__main__":
    main()
