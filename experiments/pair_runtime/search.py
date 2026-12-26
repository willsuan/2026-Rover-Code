"""Reuse independent coarse scores only as upper bounds on fused rotations."""

from __future__ import annotations

from dataclasses import dataclass
import cv2 as cv
import numpy as np

from optical_release import pose as P
from pose_runtime import rotation as B


PAD = 0.05
SHAPE = (len(P.ANGLES), P.BAND, P.BAND)


def separated(scores):
    """At least one member of each pair lies outside any 8 mm open disk.

    At 2 mm spacing these pairs are 18 mm or sqrt(288) mm apart. Both
    possibilities exceed 16 mm strictly, including after a rigid rotation.
    """
    return float(
        max(
            np.minimum(scores[:-9], scores[9:]).max(),
            np.minimum(scores[:, :-9], scores[:, 9:]).max(),
            np.minimum(scores[:-6, :-6], scores[6:, 6:]).max(),
            np.minimum(scores[6:, :-6], scores[:-6, 6:]).max(),
        )
    )


def eligible(signals):
    """Limit the arithmetic assumption to the measured camera path."""
    if (
        cv.__version__ != "4.11.0"
        or np.__version__ != "1.26.4"
        or P.RES != 2.0
        or P.MASS != 2823.3125
        or B.PREFIX != (296, 224)
        or SHAPE != (90, 57, 57)
    ):
        return False
    left, right, pair = signals
    if any(
        v.dtype != np.float32
        or v.shape != (P.SIDE, P.SIDE)
        or not np.all(np.abs(v) <= 1.001)
        for v in signals
    ):
        return False
    return np.array_equal(pair, 0.5 * (left + right))


def exact(bank, signal, i):
    entry = bank.maps[i]
    aligned = (
        B.rotate(signal, bank.transforms[i]) if entry is None else entry.remap(signal)
    )
    return B.integral_score(aligned)


@dataclass(frozen=True)
class Cut:
    first: int
    lower: float
    keep: np.ndarray
    scores: np.ndarray


def restrict(mean, sample):
    """Keep equality in original order, including ties at the padded cutoff."""
    maxima = mean.max(axis=(1, 2)).astype(np.float64)
    first = int(maxima.argmax())
    one = sample(first)
    lower = separated(one)
    keep = maxima + PAD >= lower
    keep[first] = True
    scores = np.full_like(mean, -np.inf)
    for i in np.flatnonzero(keep):
        scores[i] = one if i == first else sample(i)
        # If even one checked rotation violates the allowance, abandon the
        # reduction. The independent study also checks *every* omitted score.
        if not np.all(np.abs(np.subtract(scores[i], mean[i], dtype=np.float64)) <= PAD):
            return None
    return Cut(first, lower, keep, scores)


class Burst:
    """For one call to the existing left, right, pair reader. Never cache scenes."""

    def __init__(self, bank):
        self.bank = bank
        self.signals = []
        self.rows = []
        self.cut = None

    def coarse(self, signal):
        # A search with inadequate support never reaches coarse(). Only a
        # call containing all three grids can use a restricted third search.
        if len(self.signals) == 3:
            raise ValueError("each camera burst needs a new search")
        self.signals.append(signal)
        if len(self.signals) == 3 and eligible(self.signals):
            mean = 0.5 * (self.rows[0] + self.rows[1])
            self.cut = restrict(mean, lambda i: exact(self.bank, signal, i))
        result = self.bank.coarse(signal) if self.cut is None else self.cut.scores
        self.rows.append(result)
        return result

    def fine(self, signal, angles):
        return self.bank.fine(signal, angles)
