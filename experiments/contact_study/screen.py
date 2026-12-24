"""Offline calibration and plan selection. No actuator or simulator interfaces."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from rover_replay.records import natural
from terrain_forecast.decisions import choose, cost

LEVELS = (1, 5)  # exact percentages, using integer arithmetic throughout


def checked(scores, supported):
    if (
        not isinstance(scores, np.ndarray)
        or scores.ndim != 2
        or scores.shape[1] != 7
        or not len(scores)
        or scores.dtype.kind != "f"
        or not np.isfinite(scores).all()
        or np.any((scores < 0) | (scores > 1))
        or not isinstance(supported, np.ndarray)
        or supported.dtype != np.bool_
        or supported.shape != scores.shape
    ):
        raise ValueError("contact scores or support")


@dataclass(frozen=True)
class Threshold:
    percent: int
    positive_groups: int
    rank: int
    value: float

    def __post_init__(self):
        natural(self.percent, 1, 99)
        natural(self.positive_groups)
        natural(self.rank)
        if (
            self.rank != (self.percent * (self.positive_groups + 1)) // 100
            or type(self.value) is not float
            or not 0.0 <= self.value <= 1.0
            or (self.rank == 0 and self.value != 0.0)
        ):
            raise ValueError("inconsistent scene threshold")

    def admitted(self, scores, supported):
        checked(scores, supported)
        # A rounded float32 cutoff can change a strict comparison near a tie.
        return supported & (scores.astype(np.float64) < self.value)

    @property
    def marginal_bound(self):
        return self.rank / (self.positive_groups + 1)


def calibrate(scores, supported, contact, percent):
    checked(scores, supported)
    natural(percent, 1, 99)
    if contact.shape != scores.shape or contact.dtype != np.bool_:
        raise ValueError("expected one binary label per plan")
    per_scene = np.where(supported & contact, scores, 1.0).min(axis=1)
    minima = per_scene[contact.any(axis=1)]
    n = len(minima)
    k = percent * (n + 1) // 100
    v = float(np.partition(minima, k - 1)[k - 1]) if k else 0.0
    return Threshold(percent, n, k, v)


@dataclass(frozen=True)
class Selection:
    index: np.ndarray  # (-1 for hold), never use to index a trajectory unchecked
    held: np.ndarray
    retained: np.ndarray


def select(endpoints, admitted):
    """Center-favoring tie rule and explicit hold for every unavailable choice."""
    if (
        endpoints.ndim != 3
        or not len(endpoints)
        or endpoints.dtype.kind != "f"
        or endpoints.shape[1:] != (7, 3)
        or np.max(abs(endpoints)) > 20
        or admitted.shape != endpoints.shape[:-1]
        or admitted.dtype != np.bool_
    ):
        raise ValueError("decision alternatives")
    predicted = cost(endpoints)
    # A finite sentinel strictly above every cost also satisfies choose().
    masked = np.where(
        admitted[:, None, :], predicted, predicted.max(axis=2, keepdims=True) + 1.0
    )
    retained = admitted.sum(1)
    held = retained == 0
    return Selection(np.where(held[:, None], -1, choose(masked)), held, retained)
