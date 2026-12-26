"""Describe delay sensitivity on two selected, synthetic command histories."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

from rover_dynamics.run import Motor, PERIOD_MS
from rover_replay.records import canonical, digest, seal
from stop_replay import sensitivity
from . import stop_example


DELAYS = tuple(range(0, 601, PERIOD_MS))
OBSTACLE = {"B/129": 0, "D/172": 1}
FILE = Path(__file__).with_name("evidence") / "delay_profile.csv"


def variants(tape, obstacle):
    """Change one parameter at a time, including the block the shaft reached."""
    scene, motor = tape.scene, tape.motor
    yield "baseline", scene, motor
    for sign, tag in ((-1, "minus"), (1, "plus")):
        yield (
            "payload_" + tag,
            replace(scene, payload_kg=scene.payload_kg + 2 * sign),
            motor,
        )
        delay = tuple(x + sign for x in motor.delay)
        yield "delay_" + tag, scene, replace(motor, delay=delay)
        response = tuple(x * (1 + 0.1 * sign) for x in motor.response_s)
        yield "response_" + tag, scene, replace(motor, response_s=response)
    patches = tape.scene.patches
    block = patches[obstacle]
    for field, shift in (("height", 0.005), ("y", 0.015)):
        for sign, tag in ((-1, "minus"), (1, "plus")):
            moved = replace(block, **{field: getattr(block, field) + sign * shift})
            changed = (*patches[:obstacle], moved, *patches[obstacle + 1 :])
            yield field + "_" + tag, replace(tape.scene, patches=changed), tape.motor


def check(result, reference):
    """Match the four baseline branches from the independent full-length runs."""
    cuts = {x["cut_ms"]: x["first_ms"] for x in result["runs"]}
    if result["original"]["first_ms"] != reference["original"]["first_ms"] or any(
        cuts[t] != r["first_ms"] for t, r in reference["branches"].items()
    ):
        raise ValueError("different registered intervention")


def profile(road, step, progress=None):
    example = stop_example.load(road=road)
    alert = stop_example.observe(example["sensors"])["twist"]
    cuts = tuple(alert + d for d in DELAYS)
    course, raw = stop_example.reconstruct(example["simulator"])
    tape = SimpleNamespace(
        scene=course.ground, motor=Motor(**course.motor), commands=raw["commands"]
    )
    for name, scene, motor in variants(tape, OBSTACLE[road]):
        result = sensitivity.scan(replace(scene, step_ms=step), motor, tape, cuts)
        if tuple(r["cut_ms"] for r in result["runs"]) != cuts:
            raise ValueError("out-of-order cut times")
        if step == 2 and name == "baseline":
            if result["key"] != example["expected"]["reference"]:
                raise ValueError("different reference")
            check(result, stop_example.demonstrate(road=road, verify=True))
        if progress:
            progress(road, step, name)
        yield [
            road,
            alert,
            step,
            name,
            result["original"]["first_ms"],
            *(r["first_ms"] for r in result["runs"]),
            digest(canonical(result)),
        ]


def build(progress=None):
    buf = StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "road",
            "alarm_ms",
            "step_ms",
            "change",
            "original_ms",
            *(f"delay_{d}_ms" for d in DELAYS),
            "scan_sha256",
        ]
    )
    for road in OBSTACLE:
        for step in (2, 1, 4):
            rows = list(profile(road, step, progress))
            if len(rows) != 11 or len({row[3] for row in rows}) != 11:
                raise ValueError("incomplete sensitivity panel")
            writer.writerows(rows)
    return buf.getvalue().encode("ascii")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, nargs="?", default=FILE)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    data = build(lambda *args: print(*args, flush=True))
    if args.verify:
        if args.output.read_bytes() != data:
            raise ValueError("different delay sensitivity table")
    else:
        seal(args.output, data)
    print(digest(data))


if __name__ == "__main__":
    main()
