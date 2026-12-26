"""Freeze fixed and scaled camera radii using separate synthetic starts."""

from __future__ import annotations

import argparse
from math import ceil
from pathlib import Path
import numpy as np
from rover_replay.records import canonical, digest


COVERAGE = 0.95


def error(observation, method):
    estimate = observation["view"]["estimates"][method]
    if estimate is None:
        return None
    return float(
        np.linalg.norm(np.subtract(estimate["xy_mm"], observation["truth"]["xy_mm"]))
    )


def maxima(row):
    """One pair of maxima per start, holding paired counterfactuals together."""
    values = []
    for k in ("settled", "pulse"):
        record = row["measurements"][k]
        if not record or not record["view"]:
            continue
        view = record["view"]
        e = error(record, "paired")
        if e is not None:
            s = view["scale_mm"]
            if not np.isfinite(s) or s <= 0 or not np.isfinite(e):
                raise ValueError("invalid optical scale")
            values.append((e, e / s))
    return np.max(values, axis=0) if values else None


def limits(rows, manifest, pilot):
    selected = [v for row in rows if (v := maxima(row)) is not None]
    n = len(selected)
    rank = ceil(COVERAGE * (n + 1))
    # The small pilot cannot estimate the desired quantile. Use its observed
    # maximum to exercise the code path and label it as development only.
    if pilot:
        rank = min(n, rank)
    if not n or rank > n:
        raise ValueError("insufficient independent releases for calibration")
    fixed, multiplier = np.sort(selected, axis=0)[rank - 1]
    return dict(
        format="receiving-camera-radii-v1",
        source="synthetic",
        approval=False,
        pilot=pilot,
        calibration=manifest,
        starts=len(rows),
        available=n,
        rank=rank,
        coverage=None if pilot else COVERAGE,
        fixed_mm=float(fixed),
        multiplier=float(multiplier),
        fit=digest(Path(__file__).read_bytes()),
    )


def radius(view, profile):
    if not view or not profile or view["status"] != "available":
        return None
    return profile["multiplier"] * view["scale_mm"]


def profile(folder, b, pilot):
    from . import trial as T

    rows, key = T.load(folder, "calibration", b, pilot)
    return limits(rows, key, pilot)


def main():
    from grasp_revisit.recording import save
    from . import trial as T

    p = argparse.ArgumentParser(description=__doc__)
    T.arguments(p)
    a = p.parse_args()
    value = profile(a.root, T.E.Readers.load(), a.pilot)
    print(value)
    print(save(a.root / "limits.json", canonical(value) + b"\n", a.verify))


if __name__ == "__main__":
    main()
