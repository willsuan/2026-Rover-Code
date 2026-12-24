"""Input construction shared by the trained predictor and NumPy replay."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .observations import FUTURE, TAIL, Query, check
from .response import design, observed


class Features(NamedTuple):
    history: np.ndarray
    signals: np.ndarray
    future: np.ndarray


def as_float(x):
    return np.ascontiguousarray(x, dtype=np.float32)


def controls(prefix, plan):
    if (
        plan.ndim != 3
        or not 1 <= plan.shape[1] <= FUTURE + TAIL
        or not len(plan)
        or len(prefix) not in (1, len(plan))
    ):
        raise ValueError("incompatible candidate plans")
    check("plan", plan, (len(plan), plan.shape[1], 2), 1.200001)
    tail = np.broadcast_to(prefix, (len(plan), prefix.shape[1], 2))
    return as_float(design(np.concatenate([tail, plan], axis=1), prefix.shape[1] + 1))


def features(q: Query, lags):
    q.validate()
    x = design(q.history.actions, lags)
    y = observed(q.history)[:, lags - 1 :]
    prefix = q.history.actions[:, q.history.actions.shape[1] - lags + 1 :]
    return Features(as_float(x), as_float(y), controls(prefix, q.plan))
