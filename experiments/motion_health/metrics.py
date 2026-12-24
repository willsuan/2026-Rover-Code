"""Window statistics with a fixed nominal healthy alert budget."""

from __future__ import annotations

import math
import numpy as np


def limit(healthy, probability=0.99):
    """One-sided empirical order statistic. Diagnostic scores can be signed."""
    if (
        healthy.ndim != 1
        or not len(healthy)
        or not 0 < probability < 1
        or not np.isfinite(healthy).all()
    ):
        raise ValueError("healthy calibration windows")
    index = math.ceil(probability * (len(healthy) + 1)) - 1
    if index >= len(healthy):
        raise ValueError("too few calibration histories")
    return float(np.partition(healthy, index)[index])


def selection(scores):
    """Development-only balanced detection rate using a local development cutoff."""
    if scores.ndim != 2 or len(scores) != 5 or not np.isfinite(scores).all():
        raise ValueError("five primary conditions required")
    bound = limit(scores[0])
    return dict(
        detection=float(np.mean(scores[1:] > bound)),
        false_alert=float(np.mean(scores[0] > bound)),
    )
