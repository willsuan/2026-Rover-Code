"""Make two synthetic CSV recordings of the same movement for offline review."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from rover_dynamics.episodes import draw, simulate
from rover_dynamics.recording import SENSOR_HEADER, reference_csv
from rover_replay.records import seal, canonical, digest


def examples():
    seed = 63133
    trial = draw(seed, "test", 0)
    trace = simulate(trial)
    rng = np.random.default_rng(739)
    n = len(trace.commands)
    rates = trace.rates[1:] + rng.normal(0, 0.04, (n, 6))
    yaw = trace.twist[1:, 2] + rng.normal(0, 0.01, n)

    def sensors(bias):
        out = io.StringIO()
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(SENSOR_HEADER)
        for i in range(n):
            writer.writerow(
                [
                    i * 20,
                    *trace.commands[i],
                    *rates[i],
                    yaw[i] + (bias if i < 100 else 0),
                ]
            )
        return out.getvalue().encode()

    items = {
        "nominal.csv": sensors(0),
        "offset.csv": sensors(0.08),
        "pose.csv": reference_csv(trace.pose),
    }
    meta = dict(
        scope="synthetic",
        seed=seed,
        split="test",
        index=0,
        noise_seed=739,
        perturbation="offset.csv adds 0.08 rad/s to the first 100 yaw samples",
        files={k: digest(v) for k, v in items.items()},
    )
    return {**items, "source.json": canonical(meta) + b"\n"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    for name, raw in examples().items():
        path = a.folder / name
        if a.verify:
            if path.read_bytes() != raw:
                raise ValueError("fixture changed")
        else:
            seal(path, raw)


if __name__ == "__main__":
    main()
