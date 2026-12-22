"""Render a complete synthetic, unpowered stereo inspection with a surveyed deck."""

from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import tempfile

import numpy as np
from post_dataset import digest
from stereo_replay import replay
from ground_replay import inspect
from stereo_quality.field import render, deck_mask
from stereo_quality.terrain_eval import placements
from rover_replay.ground_trial import CASES, scenario
from rover_replay.records import canonical


def build(dest, layout="high", seed=84023):
    if dest.exists():
        raise ValueError("new destination required")
    dest.parent.mkdir(parents=True, exist_ok=True)
    mount = placements()[layout]
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        root = Path(temp)
        src = root / "stereo"
        src.mkdir()
        labels = []
        camera = None
        items = []
        for i, case in enumerate(CASES):
            s = scenario(seed, case)
            pair = render(mount, s, "granular")
            camera = pair.camera
            t = (1000 + 200 * i) * 1_000_000
            row = dict(
                epoch=2,
                frame="left_optical",
                calibration=mount.calibration,
                sample=f"view-{i:03}",
                file=f"{i}.npz",
                left_ns=t,
                right_ns=t + 300_000,
                ready_ns=t + 55_000_000,
                clock_bound_ns=400_000,
            )
            np.savez_compressed(src / row["file"], left=pair.left, right=pair.right)
            items.append(row)
            labels.append(dict(sample=row["sample"], case=case, scene=asdict(s)))
        run = dict(
            format="rectified-stereo-v1",
            run="ground-views",
            origin="synthetic",
            serial="fixture-ground",
            epoch=2,
            frame="left_optical",
            calibration=mount.calibration,
            camera=asdict(camera),
            observations=items,
        )
        (src / "run.json").write_text(json.dumps(run, sort_keys=True, indent=2) + "\n")
        (root / "truth.json").write_bytes(canonical(labels) + b"\n")
        depth = root / "depth"
        replay(src, depth)
        cal = root / "survey"
        cal.mkdir()
        np.save(cal / "occluded.npy", deck_mask(mount), allow_pickle=False)
        record = dict(
            format="ground-survey-v1",
            survey="synthetic-floor",
            serial=run["serial"],
            frame=run["frame"],
            source_sha256=digest((depth / "run.json").read_bytes()),
            mask_sha256=digest((cal / "occluded.npy").read_bytes()),
            **asdict(mount),
        )
        (cal / "mount.json").write_text(
            json.dumps(record, sort_keys=True, indent=2) + "\n"
        )
        data = inspect(depth, cal)
        (root / "inspection.json").write_bytes(canonical(data) + b"\n")
        root.rename(dest)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--layout", choices=placements(), default="high")
    p.add_argument("--seed", type=int, default=84023)
    a = p.parse_args()
    result = build(a.output, a.layout, a.seed)
    for r in result["records"]:
        print(r["sample"], r["status"], r.get("reason", ""), round(r["forward_m"], 3))
