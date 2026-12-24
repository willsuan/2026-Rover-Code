"""Portable inputs for three post hoc contact regressions in the rolling arm."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from progress_study.flights import course
from rover_dynamics.run import Motor
from rover_replay.records import canonical, digest, parse, seal
from stop_replay.recorder import Recorder
from trajectory_study.simulate import TICKS

from . import archive as A

CASES = (87, 179, 417)
METHODS = ("fix", "average", "mixed")
FIXTURE = Path(__file__).with_name("failures.json")


def pack(commands):
    # Contact can interrupt a 100 ms request at any 20 ms boundary.
    starts = np.r_[
        0, np.flatnonzero(np.any(np.diff(commands, axis=0) != 0, axis=1)) + 1
    ]
    ends = np.r_[starts[1:], len(commands)]
    return [
        [int(end), *map(float, commands[i])]
        for i, end in zip(starts, ends, strict=True)
    ]


def unpack(rows):
    if type(rows) is not list or not 1 <= len(rows) <= TICKS:
        raise ValueError("request length")
    x = np.empty((TICKS, 2))
    start = 0
    for row in rows:
        if (
            type(row) is not list
            or len(row) != 3
            or type(row[0]) is not int
            or not start < row[0] <= TICKS
        ):
            raise ValueError("request boundary")
        x[start : row[0]] = row[1:]
        start = row[0]
    if (
        start != TICKS
        or not np.isfinite(x).all()
        or np.max(abs(x)) > 1.2
        or not np.array_equal(x, x.astype(np.float32))
    ):
        raise ValueError("request values")
    if canonical(pack(x)) != canonical(rows):
        raise ValueError("noncanonical requests")
    return x


def play(index, rows):
    if type(index) is not int or index not in CASES:
        raise ValueError("case")
    c = course(A.SEED, "combined", index)
    rig = Recorder(c.ground, Motor(**c.motor))
    record = rig.simulate(unpack(rows))
    return record.contact.describe(rig.model), record


def extract(root):
    repo = A.source(root, "rolling", "combined")
    if repo.recipe["seed"] != A.SEED or repo.recipe["groups"] != A.SIZES["combined"]:
        raise ValueError("tracking source")
    cases = {}
    for i in CASES:
        _, data = next(repo.read(index=i))
        arms = {}
        for name in METHODS:
            j = repo.recipe["arms"].index(name)
            rows = pack(data["commands"][j])
            result, record = play(i, rows)
            for logged, expected in (
                (record.trace.commands, "commands"),
                (record.trace.pose, "poses"),
                (record.contact.peak, "peak"),
            ):
                if not np.array_equal(logged, data[expected][j]):
                    raise ValueError("unmatched action replay " + expected)
            arms[name] = dict(requests=rows, impact=result)
        cases[str(i)] = arms
    return (
        canonical(
            dict(
                format="rolling-contact-regressions-1",
                source=repo.inventory()[1],
                cases=cases,
            )
        )
        + b"\n"
    )


def compare(recorded, observed):
    """Check timing exactly and allow small force and position rounding."""
    if set(recorded) != set(observed):
        return False
    for k, value in recorded.items():
        if k in ("peak_n", "point_m") and value is not None and observed[k] is not None:
            if not np.allclose(value, observed[k], atol=1e-7, rtol=1e-6):
                return False
        elif value != observed[k]:
            return False
    return True


def review(raw):
    data = parse(raw)
    if (
        data["format"] != "rolling-contact-regressions-1"
        or set(data["cases"]) != {str(i) for i in CASES}
        or any(set(x) != set(METHODS) for x in data["cases"].values())
    ):
        raise ValueError("incomplete panel")
    for i in CASES:
        for name in METHODS:
            row = data["cases"][str(i)][name]
            current, _ = play(i, row["requests"])
            if not compare(row["impact"], current):
                raise ValueError(f"changed outcome on {i} {name}")
            yield i, name, current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and not args.source:
        parser.error("writing a replay requires the original source")
    if args.source:
        raw = extract(args.source)
        if args.output:
            seal(args.output, raw)
        elif FIXTURE.read_bytes() != raw:
            raise ValueError("different contact regressions")
    else:
        raw = FIXTURE.read_bytes()
    for i, k, r in review(raw):
        print(
            i, k, r["geometry"], r["first_ms"], r["observed_ms"], round(r["peak_n"], 3)
        )
    print(digest(raw))


if __name__ == "__main__":
    main()
