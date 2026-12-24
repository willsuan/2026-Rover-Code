"""Fit a bounded wheel transient from measured training encoder trajectories."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .dataset import DT, STEPS


@dataclass(frozen=True)
class Actuator:
    delay: int
    tau: float
    rate: float
    cap: float
    coupled: bool

    def predict(self, q):
        """Predict wheel rates on the original encoder ticks from the first pair."""
        u = q.commands
        if self.coupled:
            u = u / np.maximum(1.0, np.max(np.abs(u), axis=2, keepdims=True) / self.cap)
        else:
            u = np.clip(u, -self.cap, self.cap)
        state = q.initial.astype(float, copy=True)
        history = np.empty(q.commands.shape, float)
        alpha = -np.expm1(-DT / self.tau)
        change = self.rate * DT
        for k in range(STEPS):
            history[:, k] = state
            if k >= self.delay:
                delta = alpha * (u[:, k - self.delay] - state)
                state += np.minimum(change, np.maximum(-change, delta))
        return history


def estimate(data):
    """Select a paired/independent saturation model using only wheel errors."""
    measured = data.wheel
    scale = max(0.1, float(np.percentile(abs(data.query.commands), 95)))
    limits = [0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.05, 1.25, 1.75]
    options = dict(
        delay=[0, 1, 2, 3, 4, 5, 6, 8, 10, 14, 18],
        rate=[
            scale * x
            for x in (0.4, 0.55, 0.7, 0.85, 1, 1.25, 1.5, 2, 2.5, 3, 4, 6, 10, 40)
        ],
        tau=[0.015, 0.035, 0.055, 0.085, 0.12, 0.16, 0.23, 0.35, 0.5, 0.75, 1, 1.5],
        cap=[scale * x for x in limits]
        + [max(0.1, float(np.percentile(abs(measured), 99)))],
    )
    cache = {}

    def loss(params):
        if params not in cache:
            diff = params.predict(data.query) - measured
            cache[params] = float(np.mean(np.abs(diff[:, 1:])))
        return cache[params]

    def solve(coupled, tau, rate):
        point = Actuator(3, tau, scale * rate, scale, coupled)
        for _ in range(4):
            old = point
            for key, choices in options.items():
                point = min(
                    [point] + [replace(point, **{key: x}) for x in choices], key=loss
                )
            if point == old:
                break
        return point

    return min(
        (solve(c, t, r) for c in (True, False) for t, r in ((0.12, 1.5), (0.35, 6))),
        key=loss,
    )
