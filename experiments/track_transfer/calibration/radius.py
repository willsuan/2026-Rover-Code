"""A nonnegative conditional 90th percentile. No external state and no file IDs."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .. import recordings as rec

MINIMUM = 0.020
MAXIMUM = 2.0
LEVEL = 0.90
SMOOTH = 0.003
PENALTY = 0.18
INPUTS = (
    "bias",
    "speed",
    "turn",
    "speed_step",
    "turn_step",
    "lateral",
    "tilt_rate",
    "turn_discrepancy",
    "velocity_change",
    "disagreement",
    "departure",
)


def vector(x, n):
    rec.measure(x, (n,))
    if (x < 0).any() or not n:
        raise ValueError("expected nonnegative samples")


def features(packet, spread, departure):
    """History, proposal and differences *between predictions*, in physical units."""
    h, plan = packet.history, packet.control
    n = len(h)
    vector(spread, n)
    vector(departure, n)
    if plan.shape[1] != rec.STEPS:
        raise ValueError("the radius needs the entire command proposal")
    steps = np.diff(np.concatenate([h[:, -1:, :2], plan], axis=1), axis=1)
    x = np.column_stack(
        (
            np.ones(n),
            np.mean(abs(plan[:, :, 0]), axis=1) / 0.8,
            np.mean(abs(plan[:, :, 1]), axis=1) / 1.4,
            abs(steps[:, :, 0]).sum(1),
            abs(steps[:, :, 1]).sum(1) / 2.0,
            np.mean(abs(h[:, :, 3]), axis=1) / 0.10,
            np.mean(np.hypot(h[:, :, 5], h[:, :, 6]), axis=1) / 0.10,
            np.mean(abs(h[:, :, 4] - h[:, :, 7]), axis=1) / 0.20,
            np.mean(abs(np.diff(h[:, :, 2], axis=1)), axis=1) / 0.12,
            spread / 0.02,
            departure / 0.04,
        )
    )
    rec.measure(x, (n, len(INPUTS)))
    return x.clip(0, 5)


def check(x):
    rec.measure(x, (len(x), len(INPUTS)))
    if not len(x) or (x < 0).any() or (x > 5).any() or np.any(x[:, 0] != 1):
        raise ValueError("feature range or missing intercept")


@dataclass(frozen=True)
class Model:
    coefficients: tuple[float, ...]

    def __post_init__(self):
        w = np.asarray(self.coefficients)
        vector(w, len(INPUTS))
        if type(self.coefficients) is not tuple or (w > MAXIMUM).any():
            raise ValueError("unsupported scale")

    def __call__(self, x):
        check(x)
        return np.clip(MINIMUM + x @ np.array(self.coefficients), MINIMUM, MAXIMUM)


def fit(x, y):
    """Smoothed pinball objective with ridge regularization and nonnegative weights.

    Optimize by projected accelerated gradient with periodic restart. For a
    sample residual r = predicted minus measured, d(loss)/dr = sigmoid(r/s) - p.
    Its derivative is bounded by 1/(4s). The trace bounds the Gram eigenvalue.
    """
    check(x)
    vector(y, len(x))
    lipschitz = (x * x).sum() / (4 * SMOOTH * len(x)) + PENALTY
    step = 1 / lipschitz
    xt = x.T.copy() / len(x)

    def gradient(w):
        r = (MINIMUM + x @ w - y) / (2 * SMOOTH)
        return xt @ (0.5 + 0.5 * np.tanh(r) - LEVEL) + PENALTY * w

    w = np.zeros(x.shape[1])
    prev = w
    for k in range(8000):
        i = k % 192
        v = w + (w - prev) * i / (i + 3)
        prev, w = w, np.maximum(0, v - step * gradient(v))
        if i == 191:
            err = np.max(abs(w - np.maximum(0, w - gradient(w))))
            if err < 1.0e-8:
                return Model(tuple(map(float, w)))
    raise ValueError("conditional quantile did not converge")
