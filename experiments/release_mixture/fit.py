"""Fit empirical optical residuals from the prior synthetic calibration starts."""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from rover_replay.records import canonical, digest
from optical_release import reader as R


def fit(rows, manifest):
    prior = R.issued()
    if manifest != prior["calibration"] or len(rows) != prior["starts"]:
        raise ValueError("expected the original optical calibration archive")
    groups = []
    for row in rows:
        values = []
        for key in ("settled", "pulse"):
            read = row["measurements"][key]
            if not read or not read["view"]:
                continue
            view = read["view"]
            pose = view["estimates"]["paired"]
            if pose is not None:
                error = np.subtract(read["truth"]["xy_mm"], pose["xy_mm"])
                if not np.isfinite(view["scale_mm"]) or view["scale_mm"] <= 0:
                    raise ValueError("invalid calibration scale")
                values.append([*(error / view["scale_mm"]).tolist(), pose["yaw_rad"]])
        if values:
            groups.append(values)
    if len(groups) != prior["available"]:
        raise ValueError("incomplete calibration set")
    return dict(
        format="receiving-residuals-v1",
        source="synthetic",
        approval=False,
        calibration=manifest,
        starts=len(rows),
        available=len(groups),
        columns=["x_per_scale", "y_per_scale", "yaw_rad", "mass"],
        samples=[[*v, 1.0 / len(groups) / len(g)] for g in groups for v in g],
        fit=digest(Path(__file__).read_bytes()),
    )


def main():
    from optical_release import trial as O

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path, help="original optical study root")
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    data = fit(*O.load(args.archive, "calibration", O.E.Readers.load(), False))
    print(
        len(data["samples"]), R.save(args.output, canonical(data) + b"\n", args.verify)
    )


if __name__ == "__main__":
    main()
