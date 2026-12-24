"""Causal multi-output kernel regression on the residual path of a fixed model."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from . import chassis as C, data as D, metrics as M

# Standardized command / observed-state distances. A unit difference should
# need substantially more evidence than another nearby sample at the same speed.
GRID = ((0.45, 0.05), (0.8, 0.05), (1.2, 0.05), (0.8, 0.25), (1.2, 0.25))
ADAPT = (1.0, 0.35)


def design(q):
    forward, omega = C.demand(q)
    r = q.robot
    v0, w0 = C.initial(q)
    wheels = (q.wheels[:, 1] - q.wheels[:, 0]) * r.radius / r.width
    start = np.column_stack([v0 / r.speed, w0 / r.turn, wheels / r.turn])
    c = np.stack([forward / r.speed, omega / r.turn], axis=2)
    ticks = np.arange(1, c.shape[1] + 1)
    avg = np.cumsum(c, axis=1) / ticks[None, :, None]
    init = np.broadcast_to(start[:, None], (*c.shape[:2], 3))
    # Include initial mismatch to distinguish steady commands from abrupt changes.
    return np.concatenate(
        [avg, c * 0.5, init * 0.65, (init[..., :2] - avg) * 0.65], axis=2
    )


def matrix(a, b, width):
    dist = (
        np.sum(a * a, axis=1)[:, None] + np.sum(b * b, axis=1)[None, :] - 2 * (a @ b.T)
    )
    return np.exp((-0.5 / width**2) * np.maximum(dist, 0))


def encode(reference, base, r):
    dif = reference - base
    yaw = dif[..., 2]
    return np.concatenate(
        [dif[..., :2] / r.speed, np.sin(yaw)[..., None], (np.cos(yaw) - 1)[..., None]],
        axis=2,
    )


@dataclass(frozen=True)
class Kernel:
    vehicle: str
    basis: np.ndarray
    coefficients: np.ndarray
    width: float

    def __post_init__(self):
        if self.vehicle not in D.ROBOTS or not 0.0 < self.width <= 10.0:
            raise ValueError("kernel settings")
        n = len(self.basis)
        if not 1 <= n <= 2048:
            raise ValueError("empty or oversized basis")
        D.check_array(self.basis, (n, D.STEPS, 9))
        D.check_array(self.coefficients, (n, D.STEPS, 4))

    def apply(self, q, base):
        if q.vehicle != self.vehicle:
            raise ValueError("kernel vehicle")
        D.check_array(base, (*q.plan.shape[:2], 3))
        x = design(q)
        result = np.empty_like(base, dtype=float)
        for j in range(x.shape[1]):
            w = matrix(x[:, j], self.basis[:, j], self.width)
            raw = w @ self.coefficients[:, j]
            result[:, j, :2] = base[:, j, :2] + raw[:, :2] * q.robot.speed
            result[:, j, 2] = base[:, j, 2] + np.arctan2(raw[:, 2], 1.0 + raw[:, 3])
        if not np.isfinite(result).all():
            raise ValueError("nonfinite kernel prediction")
        return result


def fit(panel, base, cfg):
    if panel.split not in ("fit", "support"):
        raise ValueError("reserved observations cannot fit a kernel")
    q = panel.request
    D.check_array(base, panel.target.shape)
    width, regularizer = cfg
    if not 0 < regularizer <= 100 or not 0 < width <= 10:
        raise ValueError("invalid kernel regularizer or width")
    x = design(q)
    y = encode(panel.target, base, q.robot)
    alpha = np.empty_like(y)
    for j in range(D.STEPS):
        k = matrix(x[:, j], x[:, j], width)
        k.flat[:: len(x) + 1] += regularizer
        alpha[:, j] = np.linalg.solve(k, y[:, j])
    return Kernel(q.vehicle, x, alpha, width)


def choose(train, dev, model):
    if (
        train.split != "fit"
        or dev.split != "dev"
        or train.request.vehicle != dev.request.vehicle
    ):
        raise ValueError("fit and development pair required")
    a = model.predict(train.request)
    b = model.predict(dev.request)
    values = []
    for cfg in GRID:
        kernel = fit(train, a, cfg)
        result = kernel.apply(dev.request, b)
        values.append(M.score(dev, result))
    if not np.isfinite(values).all():
        raise ValueError("nonfinite kernel metrics")
    return GRID[int(np.argmin(values))], values


def calibrated(panel, original, other, new):
    if panel.split != "support" or len(panel.groups) not in D.SHOTS[1:]:
        raise ValueError("target support required")
    return fit(panel, original, ADAPT).apply(other, new)
