"""Closed sensor contract for a local, short-horizon predictor."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rover_dynamics import observations as o


@dataclass(frozen=True)
class History:
    """Twenty completed command blocks and camera / angular motion estimates."""

    actions: np.ndarray
    motion: np.ndarray

    def __post_init__(self):
        n = len(self.actions)
        if not 1 <= n <= 32768:
            raise ValueError("history count")
        o.check("actions", self.actions, (n, o.PAST, 2), 1.20001)
        o.check("velocity", self.motion, (n, o.PAST, 3), 12.0)

    def take(self, i):
        return History(self.actions[i], self.motion[i])

    def reflect(self):
        return History(
            self.actions[..., ::-1], self.motion * np.array([1.0, -1.0, -1.0], "f4")
        )


def check(plan, n):
    if (
        not isinstance(plan, np.ndarray)
        or plan.ndim != 3
        or not 1 <= plan.shape[1] <= o.FUTURE + o.TAIL
        or not 1 <= len(plan) <= 32768
        or n not in (1, len(plan))
    ):
        raise ValueError("forecast dimensions")
    o.check("proposals", plan, (*plan.shape[:2], 2), 1.20001)
