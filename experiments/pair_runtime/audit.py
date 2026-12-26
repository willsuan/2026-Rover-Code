"""Independently check every fused score, including discarded rotations."""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2 as cv
import numpy as np

from optical_release import pose as P, reader as R, score as S
from pose_runtime import reader as Q, rotation
from rover_replay.records import canonical, digest

from . import search as A


def review(inputs, bank):
    data = Q.inspect(*inputs, bank)
    state = S.require_jaw(data["optical_interval"], data["closed_then_open"])
    return dict(review=data, state=state)


class Full:
    """Keep the original 301 × 301 rotations as a separate arithmetic audit."""

    def __init__(self):
        self.rows = []
        self.signals = []

    def coarse(self, signal):
        self.signals.append(signal)
        self.rows.append(self.fine(signal, P.ANGLES))
        return self.rows[-1]

    @staticmethod
    def fine(signal, angles):
        return np.stack([P.evaluate(signal, angle) for angle in angles])


class Mean:
    """Diagnostic ablation only. Never used to return a measurement."""

    def __init__(self, full, mean):
        self.steps = iter(zip(full.signals, [*full.rows[:2], mean], strict=True))

    def coarse(self, signal):
        original, table = next(self.steps)
        if original.tobytes() != signal.tobytes():
            raise ValueError("different grid for mean ablation")
        return table

    fine = staticmethod(Full.fine)


def equal(measured, expected):
    if canonical(measured) != canonical(expected):
        raise ValueError("different optical measurement")


def same(a, b):
    if a.shape != b.shape or a.dtype != b.dtype or a.tobytes() != b.tobytes():
        raise ValueError("different exact score or camera input")


def compare(full, burst):
    """Check all inputs, every full eye, every retained fused score."""
    for old, new in zip(full.signals, burst.signals, strict=True):
        same(old, new)
    if len(full.rows) != len(burst.rows):
        raise ValueError("different number of searches")
    if len(full.rows) < 3:
        if burst.cut is not None:
            raise ValueError("reduced without two independent eyes")
        for old, new in zip(full.rows, burst.rows, strict=True):
            same(old, new)
        return
    cut = burst.cut
    if cut is None:
        raise ValueError("reduction unavailable on this build or allowance exceeded")
    for old, new in zip(full.rows[:2], burst.rows[:2], strict=True):
        same(old, new)
    same(full.rows[-1][cut.keep], burst.rows[-1][cut.keep])
    if not np.isneginf(burst.rows[-1][~cut.keep]).all():
        raise ValueError("invalid omitted score")


def difference(original, naive):
    a, b = original["review"], naive["review"]
    x, y = (review["view"]["observations"]["pair"]["raster"] for review in (a, b))
    return dict(
        changed=canonical(original) != canonical(naive),
        gap_error=abs(x["gap"] - y["gap"]),
        fine_changed=x["xy_mm"] != y["xy_mm"] or x["yaw_rad"] != y["yaw_rad"],
        radius_changed=a["radius_mm"] != b["radius_mm"],
        status_changed=a["view"]["status"] != b["view"]["status"],
        state_changed=original["state"] != naive["state"],
    )


def check(full, mean, cut, raster):
    """Calculate deviations in double precision for every translation."""
    deltas = np.abs(np.subtract(full, mean, dtype=np.float64))
    error = float(deltas.max())
    true = full.max(axis=(1, 2)).astype(float)
    estimated = mean.max(axis=(1, 2)).astype(float)
    upper = estimated + A.PAD
    lower = cut.lower
    kept = cut.keep
    winner = int(true.argmax())
    if (
        error > A.PAD
        or np.any(true > upper)
        or cut.first != int(estimated.argmax())
        or not np.array_equal(kept, upper >= lower)
        or not kept[winner]
        or lower > raster["score"] - raster["gap"] + 1e-14
        or np.any(true[~kept] >= lower)
    ):
        raise ValueError("invalid fused upper or alternative lower bound")
    return dict(
        seed=cut.first,
        winner=winner,
        lower=lower,
        kept=int(kept.sum()),
        scores=full.size,
        different=int(np.count_nonzero(deltas)),
        max_error=error,
        omitted_margin=lower - float(true[~kept].max()) if not kept.all() else None,
    )


def witness(scores, lower, i):
    """Recover a concrete pair of bound witnesses from the independently scored grid."""
    for dy, dx in ((9, 0), (0, 9), (6, 6), (6, -6)):
        y, x = np.nonzero(scores >= lower)
        valid = (y + dy < P.BAND) & (x + dx >= 0) & (x + dx < P.BAND)
        y, x = y[valid], x[valid]
        joint = np.minimum(scores[y, x], scores[y + dy, x + dx])
        candidates = np.flatnonzero(joint == lower)
        if len(candidates):
            j = candidates[0]
            pairs = [(y[j], x[j]), (y[j] + dy, x[j] + dx)]
            return [
                dict(
                    score=float(scores[v, u]),
                    xy_mm=(P.rotate(P.ANGLES[i]) @ [P.GRID[u], P.GRID[v]]).tolist(),
                )
                for v, u in pairs
            ]
    raise ValueError("missing separated poses")


def trace(full, mean, cut):
    estimated = mean.max(axis=(1, 2)).astype(float)
    actual = full.max(axis=(1, 2)).astype(float)
    return dict(
        angles_deg=np.rad2deg(P.ANGLES).tolist(),
        estimated_max=estimated.tolist(),
        audited_max=actual.tolist(),
        upper=(estimated + A.PAD).tolist(),
        kept=cut.keep.tolist(),
        witnesses=witness(full[cut.first], cut.lower, cut.first),
    )


def audit(inputs, banks, original, *, angles=False):
    """Untimed. All diagnostics must agree with the independently timed reader."""
    exact = Full()
    equal(review(inputs, exact), original)
    result = dict(
        tables=[digest(a.astype("<f4", copy=False).tobytes()) for a in exact.rows],
        reduction=None,
        mean=None,
    )
    for bank in banks:
        burst = A.Burst(bank)
        equal(review(inputs, burst), original)
        compare(exact, burst)
        if len(exact.rows) < 3:
            continue
        mean = 0.5 * (exact.rows[0] + exact.rows[1])
        raster = original["review"]["view"]["observations"]["pair"]["raster"]
        metrics = check(exact.rows[2], mean, burst.cut, raster)
        if result["reduction"] is not None:
            equal(metrics, result["reduction"])
        else:
            result["reduction"] = metrics
            naive = review(inputs, Mean(exact, mean))
            result["mean"] = difference(original, naive)
            if angles:
                result["angles"] = trace(exact.rows[2], mean, burst.cut)
    return result


def inspect(folder, marker):
    receipt, spec, depth = R.load(folder)
    profile = R.issued() if spec["source"] == "synthetic" else None
    inputs = (spec["cameras"], depth, spec["jaw"], marker, profile)
    original = review(inputs, None)
    checked = audit(inputs, [rotation.Bank.build(False)], original, angles=True)
    return dict(
        format="paired-rotation-audit-v1",
        scope="offline-diagnostic",
        approval=False,
        source=spec["source"],
        capture=receipt,
        pad=A.PAD,
        profile=R.PROFILE if profile else None,
        **original,
        **checked,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--marker-mm", type=float, nargs=2, required=True, metavar=("X", "Y")
    )
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    cv.setNumThreads(1)
    record = inspect(args.capture, args.marker_mm)
    print(
        record["reduction"], R.save(args.output, canonical(record) + b"\n", args.verify)
    )


if __name__ == "__main__":
    main()
