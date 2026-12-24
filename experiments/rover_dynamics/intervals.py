"""Diagnostic joint path envelopes, calibrated on independent simulated drives.

These empirical radii must not be used as geometric clearance or stop bounds.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .observations import FUTURE

FLOOR = np.array([0.001, 0.001])


def deviations(path, truth):
    if (
        path.shape != truth.shape
        or path.ndim != 3
        or path.shape[1] < FUTURE
        or path.shape[2] != 3
        or len(path) < 1
        or not np.isfinite(path).all()
        or not np.isfinite(truth).all()
    ):
        raise ValueError("path alignment")
    delta = path[:, :FUTURE] - truth[:, :FUTURE]
    # Supremum errors across the full observed interval, in continuous yaw.
    return np.stack(
        (np.linalg.norm(delta[:, :, :2], axis=2).max(1), np.abs(delta[:, :, 2]).max(1)),
        axis=1,
    )


def features(q, forecast):
    """Whole-plan uncertainty scores. Estimated paths themselves stay causal."""
    q.validate()
    u = q.plan[:, :FUTURE]
    h = q.history
    if len(q.plan) != len(forecast.context) or u.shape[1] != FUTURE:
        raise ValueError("one identification per historical drive")

    def stats(x):
        return [
            np.mean(np.abs(x), axis=1),
            np.max(np.abs(x), axis=1),
            np.mean(abs(np.diff(x, axis=1)), axis=1),
        ]

    v = forecast.twist[:, :FUTURE]
    rates = h.encoder.reshape(len(u), -1, 2, 3)
    fit = np.sqrt(np.mean(forecast.residual[:, :2] ** 2, axis=1))
    yfit = forecast.residual[:, 2]
    result = np.column_stack(
        [
            *stats(u.mean(2)),
            *stats(u[:, :, 1] - u[:, :, 0]),
            *stats(h.actions.mean(2)),
            *stats(h.actions[:, :, 1] - h.actions[:, :, 0]),
            *stats(v[:, :, 2]),
            *stats(v[:, :, 0]),
            np.linalg.norm(forecast.context, axis=1),
            np.log1p(40 * fit),
            np.log1p(40 * yfit),
            np.max(abs(h.gyro), axis=1),
            np.max(abs(h.encoder), axis=(1, 2)),
            np.max(np.ptp(rates, axis=3), axis=(1, 2)),
            np.linalg.norm(u[:, 0] - h.actions[:, -1], axis=1),
            np.max(np.abs(u), axis=(1, 2)) - np.max(np.abs(h.actions), axis=(1, 2)),
        ]
    )
    if not np.isfinite(result).all():
        raise ValueError("non-finite context diagnostics")
    return result.astype(float)


@dataclass(frozen=True)
class Scale:
    mean: np.ndarray
    spread: np.ndarray
    beta: np.ndarray
    origin: np.ndarray

    @classmethod
    def fit(cls, values, residuals, *, constant=False):
        n = len(values)
        if (
            values.ndim != 2
            or residuals.shape != (n, 2)
            or n < 50
            or not np.isfinite(values).all()
            or not np.isfinite(residuals).all()
            or np.min(residuals) < 0
        ):
            raise ValueError("scale inputs")
        center = values.mean(0)
        spread = np.maximum(values.std(0), 0.001)
        x = np.clip((values - center) / spread, -4, 4)
        y = np.log(FLOOR + residuals)
        origin = y.mean(0)
        if constant:
            beta = np.zeros((x.shape[1], 2))
        else:
            gram = np.einsum("ni,nj->ij", x, x) + np.eye(x.shape[1]) * (0.04 * n)
            beta = np.linalg.solve(gram, np.einsum("ni,nj->ij", x, y - origin))
        return cls(center, spread, beta, origin)

    def predict(self, values):
        if (
            values.ndim != 2
            or values.shape[1] != len(self.mean)
            or not np.isfinite(values).all()
        ):
            raise ValueError("prediction inputs")
        x = np.clip((values - self.mean) / self.spread, -4, 4)
        log_scale = self.origin + np.einsum("ni,ij->nj", x, self.beta)
        return np.maximum(FLOOR, np.exp(np.clip(log_scale, -9, 3)))


def threshold(scores, probability=0.95):
    if (
        scores.ndim != 1
        or not 0 < probability < 1
        or not np.isfinite(scores).all()
        or not len(scores)
        or np.min(scores) < 0
    ):
        raise ValueError("calibration scores")
    rank = math.ceil((len(scores) + 1) * probability)
    if rank > len(scores):
        raise ValueError("too few calibration drives")
    return float(np.partition(scores, rank - 1)[rank - 1])


@dataclass(frozen=True)
class Envelope:
    scale: Scale
    multiplier: float
    probability: float

    @classmethod
    def calibrate(cls, scale, values, residuals, *, probability=0.95):
        if (
            residuals.shape != (len(values), 2)
            or not np.isfinite(residuals).all()
            or np.min(residuals) < 0
        ):
            raise ValueError("paired residuals")
        scores = (residuals / scale.predict(values)).max(1)
        return cls(scale, threshold(scores, probability), probability)

    def radii(self, values):
        return self.scale.predict(values) * self.multiplier

    def summary(self, values, residuals):
        if (
            residuals.shape != (len(values), 2)
            or not np.isfinite(residuals).all()
            or np.min(residuals) < 0
        ):
            raise ValueError("paired residuals")
        radius = self.radii(values)
        inside = (residuals <= radius).all(1)
        return dict(
            target=self.probability,
            covered=int(inside.sum()),
            drives=len(inside),
            fraction=float(np.mean(inside)),
            median_position_m=float(np.median(radius[:, 0])),
            median_heading_rad=float(np.median(radius[:, 1])),
            position_p95_m=float(np.percentile(radius[:, 0], 95)),
            heading_p95_rad=float(np.percentile(radius[:, 1], 95)),
        )
