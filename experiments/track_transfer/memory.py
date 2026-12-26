"""A command-only control with a short, fitted impulse response."""

from __future__ import annotations
from dataclasses import dataclass

import numpy as np
from . import recordings as rec, mechanics as mech

# At full travel demand each of two side speeds should remain bounded.
# Use a narrow range around the effective lengths represented by the plant.
LENGTHS = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)
TAPS = rec.HISTORY + 1


def features(u):
    v, w = u[..., 0], u[..., 1]
    z = []
    for k in LENGTHS:
        denominator = np.maximum(1.0, abs(v) + k * abs(w))
        z.extend([v / denominator, w / denominator])
    # The fit captures deviations from a common equilibrium when reversing.
    x, r = z[6:8]
    z.extend([x * abs(x), x * abs(r), r * abs(x), r * abs(r), x * r, v * r])
    return np.stack(z, axis=-1)


def filterbank(control):
    """Causal windows in chronological order. Leading context is measured demand."""
    current = features(control[:, rec.HISTORY :])
    # Keep delayed deviations compact. The last element (time 0) is
    # represented exactly by current. Earlier taps are relative to it.
    cmd = features(control)[..., 6:8]
    taps = np.lib.stride_tricks.sliding_window_view(cmd, TAPS, axis=1)
    changes = (taps[..., :-1] - taps[..., -1:]).reshape(len(taps), taps.shape[1], -1)
    return np.concatenate([current, changes], axis=2)


@dataclass(frozen=True)
class Bank:
    coefficient: np.ndarray

    def __post_init__(self):
        rec.measure(self.coefficient, (3, 40))
        if np.max(abs(self.coefficient)) > 50:
            raise ValueError("unbounded coefficients")

    def rates(self, q):
        full = np.concatenate([q.history[:, :, :2], q.control], axis=1)
        return np.clip(filterbank(full) @ self.coefficient.T, -mech.BOUNDS, mech.BOUNDS)


def fit(panel):
    if panel.split != "fit" or not panel.active:
        raise ValueError("active fit data required")
    ix = slice(None, None, 5)
    q = panel.request.take(ix)
    x = filterbank(np.concatenate([q.history[:, :, :2], q.control], axis=1))
    y = panel.future[ix, :, :3]
    return Bank(mech.regress(x, y)[0])
