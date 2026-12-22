"""Time complete paired solves and require identical outputs for every case."""

import argparse
import time
from pathlib import Path

import numpy as np

from rover_replay.planning import Terrain
from rover_replay.records import canonical, digest, parse, natural
from rover_replay.terrain_trial import CASES


def compare(root: Path, repeats: int):
    natural(repeats, 1, 100)
    receipt = {"python": [], "native": []}
    run = 0
    meta = parse((root / "source.json").read_bytes())
    for name in ("west", "central", "east"):
        z = np.load(root / ("utah_" + name) / "elevation.npy", allow_pickle=False)
        if (
            digest(z.astype("<f4").tobytes())
            != meta["patches"][name]["source_float32_le_sha256"]
        ):
            raise ValueError("map mismatch")
        grid = Terrain(z[::-1], np.zeros_like(z, bool), 1.0, (0.0, 0.0), 0.81)
        for backend in receipt:
            grid.solve(*CASES[0], backend=backend)
        for rep in range(repeats):
            for start, goal in CASES:
                for weight in (0.0, 1.0):
                    results = []
                    for backend in list(receipt)[:: (-1 if (rep + run) % 2 else 1)]:
                        before = time.perf_counter_ns()
                        p = grid.solve(
                            start, goal, slope_weight=weight, backend=backend
                        )
                        elapsed = (time.perf_counter_ns() - before) * 1e-6
                        results.append(p)
                        receipt[backend].append(elapsed)
                    if results[0] != results[1]:
                        raise ValueError(f"diverged at {name} {start} {goal} {weight}")
                    run += 1
    rng = np.random.default_rng(3718)
    speed = np.array(receipt["python"]) / np.array(receipt["native"])
    resamples = rng.choice(speed, size=(3000, len(speed)))
    return {
        "paired": run,
        "median_paired_speedup": float(np.median(speed)),
        "resampled_median_interval": np.percentile(
            np.median(resamples, axis=1), [2.5, 97.5]
        ).tolist(),
        "metrics": {
            k: {"median_ms": float(np.median(v)), "p95_ms": float(np.percentile(v, 95))}
            for k, v in receipt.items()
        },
        "times_ms": receipt,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    print(canonical(compare(args.source, args.repeats)).decode())
