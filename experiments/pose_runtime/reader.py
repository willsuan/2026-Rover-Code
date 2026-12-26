"""Warm exact-prefix optical review on offline paired receiving depths."""

from __future__ import annotations
import argparse
from dataclasses import asdict
from math import hypot, pi
from pathlib import Path
import cv2 as cv
import numpy as np

from optical_release import detector as D, pose as P, refine, reader as R
from rover_replay.records import canonical
from . import rotation


def search(grid, bank):
    """Mirror the reference ranking and independent alternative-peak check."""
    if (
        grid.signal.shape != (P.SIDE, P.SIDE)
        or grid.support.shape != (P.SIDE, P.SIDE)
        or not np.isfinite(grid.signal).all()
        or not np.isfinite(grid.support).all()
        or np.any(abs(grid.signal) > grid.support + 1e-5)
        or np.any(grid.support > 1.0001)
    ):
        raise ValueError("broken occupancy map")
    if float(grid.support.mean()) < 0.03 or np.count_nonzero(grid.signal > 0.35) < 180:
        return None
    coarse = bank.coarse(grid.signal)
    j = int(coarse.reshape(len(P.ANGLES), -1).max(axis=1).argmax())
    angles = P.ANGLES[j] + P.FINE
    fine = bank.fine(grid.signal, angles)
    k, y, x = np.unravel_index(fine.argmax(), fine.shape)
    theta = float(angles[k])
    score = float(fine[k, y, x])
    dx = (
        P.subpixel(score, fine[k, y, x - 1], fine[k, y, x + 1])
        if 0 < x < P.BAND - 1
        else 0.0
    )
    dy = (
        P.subpixel(score, fine[k, y - 1, x], fine[k, y + 1, x])
        if 0 < y < P.BAND - 1
        else 0.0
    )
    xy = P.rotate(theta) @ np.array([P.GRID[x] + P.RES * dx, P.GRID[y] + P.RES * dy])
    alternate = -float("inf")
    for angle, s in zip(P.ANGLES, coarse, strict=True):
        a, b = P.rotate(angle).T @ xy
        distance = (P.LOCAL_X - a) ** 2 + (P.LOCAL_Y - b) ** 2
        alternate = max(alternate, float(s[distance >= 8**2].max()))
    return P.Fit(
        tuple(map(float, xy)),
        float((theta + pi) % (2 * pi) - pi),
        score,
        score - alternate,
        *P.region(grid, xy, theta),
        bool(x == 0 or y == 0 or x == P.BAND - 1 or y == P.BAND - 1 or hypot(*xy) > 51),
    )


def solve(grid, bank):
    peak = search(grid, bank)
    reason = D.reject(peak)
    edge = refine.fit(grid, peak) if reason is None else None
    if edge is None and reason is None:
        reason = "edge_fit"
    return dict(
        raster=asdict(peak) if peak is not None else None,
        edge=asdict(edge) if edge is not None else None,
        reason=reason,
    )


def measure(cameras, depth, bank):
    D.validate(cameras, depth)
    left, right, pair = [solve(grid, bank) for grid in P.maps(cameras, depth)]
    spread, yaw, status, scale = D.compare(pair, left, right)
    return dict(
        status=status,
        spread_mm=spread,
        spread_yaw_rad=yaw,
        scale_mm=scale,
        estimates=dict(paired=pair["edge"] if status == "available" else None),
        observations=dict(first=left, second=right, pair=pair),
    )


def inspect(cameras, depth, slides, goal, profile, bank):
    view = D.measure(cameras, depth) if bank is None else measure(cameras, depth, bank)
    jaw = D.jaws(**slides) if slides is not None else None
    return R.diagnose(goal, view, jaw, profile)


def review(folder, goal, bank):
    receipt, spec, depth = R.load(folder)
    profile = R.issued() if spec["source"] == "synthetic" else None
    return dict(
        format="receiving-camera-review-v1",
        scope="offline-diagnostic",
        approval=False,
        source=spec["source"],
        capture=receipt,
        profile=R.PROFILE if profile else None,
        **inspect(spec["cameras"], depth, spec["jaw"], goal, profile, bank),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--marker-mm", type=float, nargs=2, required=True, metavar=("X", "Y")
    )
    p.add_argument("--maps", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    bank = rotation.Bank.build(a.maps)
    record = review(a.capture, a.marker_mm, bank)
    print(
        record["view"]["status"], R.save(a.output, canonical(record) + b"\n", a.verify)
    )


if __name__ == "__main__":
    main()
