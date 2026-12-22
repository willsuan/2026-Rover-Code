"""Independent discrete Fréchet score for two ordered samples of a path.

Use this only after a run. The return controller cannot query these arrays.
"""

from __future__ import annotations

import math
import numpy as np


def distance(first, second):
    """Exact monotone alignment, including both endpoints, linear memory.

    Each cell extends the best predecessor (advance either curve or both).
    Its cost is the larger of that cost and this pair's squared separation.
    Anti-diagonals have no internal dependencies, so NumPy can update an
    entire front at once. An arbitrary loop cannot be skipped.
    """

    def xy(rows):
        a = np.asarray(rows, dtype=np.float64)
        if (
            a.ndim != 2
            or a.shape[1] != 2
            or not 1 <= len(a) <= 5000
            or not np.isfinite(a).all()
            or np.max(np.abs(a)) > 10000
        ):
            raise ValueError("invalid_path")
        return a[np.r_[True, np.any(a[1:] != a[:-1], axis=1)]]

    a, b = xy(first), xy(second)
    if len(a) > len(b):
        a, b = b, a
    n, m = len(a), len(b)
    x, y = a.T
    u, v = b.T
    prior, last, current = np.full((3, n + 2), np.inf, dtype=np.float64)
    prior[0] = 0.0
    for k in range(n + m - 1):
        start, stop = max(0, k - m + 1), min(n, k + 1)
        i = slice(start, stop)
        j = slice(start + 1, stop + 1)
        other = slice(k - stop + 1, k - start + 1)
        dx = x[i] - u[other][::-1]
        dy = y[i] - v[other][::-1]
        current.fill(np.inf)
        current[j] = np.maximum(
            dx * dx + dy * dy, np.minimum(prior[i], np.minimum(last[i], last[j]))
        )
        prior, last, current = last, current, prior
    return math.sqrt(float(last[n]))
