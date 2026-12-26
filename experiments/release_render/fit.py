"""Re-estimate the same optical uncertainty only on the rerendered calibration."""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from optical_release import calibrate as C, pose as P, reader as R
from release_mixture.reader import Empirical
from rover_replay.records import canonical, digest

FORMAT = "receiving-scalar-calibration-v1"


def fit(rows, manifest, pilot):
    limits = C.limits(rows, manifest, pilot)
    groups = []
    for row in rows:
        values = []
        for k in ("settled", "pulse"):
            read = row["measurements"][k]
            if read and read["view"] and read["view"]["status"] == "available":
                pose = read["view"]["estimates"]["paired"]
                error = np.subtract(read["truth"]["xy_mm"], pose["xy_mm"])
                values.append(
                    [*(error / read["view"]["scale_mm"]).tolist(), pose["yaw_rad"]]
                )
        if values:
            groups.append(values)
    n = len(groups)
    if n != limits["available"]:
        raise ValueError("different calibration eligibility")
    return dict(
        format=FORMAT,
        source="synthetic",
        approval=False,
        pilot=pilot,
        limits=limits,
        samples=[[*v, 1.0 / n / len(g)] for g in groups for v in g],
        fit=digest(Path(__file__).read_bytes()),
    )


def model(data):
    if (
        data["format"] != FORMAT
        or data["source"] != "synthetic"
        or data["approval"] is not False
        or data["pilot"] != data["limits"]["pilot"]
        or data["limits"]["source"] != "synthetic"
    ):
        raise ValueError("unknown scalar calibration")
    rows = np.asarray(data["samples"], float)
    if (
        rows.ndim != 2
        or rows.shape[1] != 4
        or not np.isfinite(rows).all()
        or np.any(rows[:, 3] <= 0)
        or abs(rows[:, 3].sum() - 1) > 1.0e-10
    ):
        raise ValueError("invalid scalar distribution")
    shaft = np.array([v[:2] @ P.rotate(v[2]) for v in rows])
    return data["limits"], Empirical(rows[:, :2], shaft, rows[:, 3])


def compute(folder, b, pilot):
    from . import trial as T

    rows, key = T.load(folder, "calibration", pilot, b)
    return fit([T.recover(v) for v in rows], key, pilot)


def main():
    from . import trial as T

    p = argparse.ArgumentParser(description=__doc__)
    T.O.arguments(p)
    a = p.parse_args()
    data = compute(a.root, T.Inputs.load(), a.pilot)
    model(data)
    print(data["limits"], len(data["samples"]))
    print(R.save(a.root / "scalar.json", canonical(data) + b"\n", a.verify))


if __name__ == "__main__":
    main()
