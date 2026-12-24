"""Compact sensor checks and a supervised statistical comparator.

No input can encode a simulator flag, a future sample or a requested plan.
All controls are the commands already issued during the historical window.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rover_dynamics.motion import sides
from rover_dynamics.observations import History, TRACK, RADIUS
from .signals import PRIMARY

LAGS = 6
CHANNELS = 20


def lagged(actions):
    n, t, _ = actions.shape
    padded = np.pad(actions, ((0, 0), (LAGS - 1, 0), (0, 0)))
    return np.concatenate([padded[:, k : k + t] for k in reversed(range(LAGS))], axis=2)


def fit_filter(h: History):
    """Least-squares nominal wheel/yaw response. Fit on undamaged training only."""
    h.validate()
    x = lagged(h.actions).reshape(-1, 2 * LAGS).astype(float)
    y = np.concatenate([sides(h.encoder), h.gyro[:, :, None]], axis=2).reshape(-1, 3)
    gram = x.T @ x + np.eye(2 * LAGS) * len(x) * 1e-6
    return np.linalg.solve(gram, x.T @ y.astype(float)).astype("f4")


def changes(values):
    return np.diff(values, axis=1, prepend=np.zeros_like(values[:, :1]))


def channels(h: History, kernel):
    h.validate()
    if kernel.shape != (2 * LAGS, 3) or not np.isfinite(kernel).all():
        raise ValueError("response coefficients")
    side = sides(h.encoder).astype("f4")
    gyro = h.gyro.astype("f4")
    actions = h.actions.astype("f4")
    wheel = h.encoder.reshape(*side.shape, 3) * RADIUS
    dev = wheel - side[..., None]
    ref = np.einsum("ntp,po->nto", lagged(actions), kernel)
    residual = side - ref[:, :, :2]
    yaw = gyro - ref[:, :, 2]
    yaw_difference = gyro - (side[:, :, 1] - side[:, :, 0]) / TRACK
    # A small observed change despite a large prediction is an important
    # distinction in a freeze. Preserve both magnitudes and signed changes.
    a = np.concatenate(
        [
            actions,
            side,
            gyro[:, :, None],
            2 * changes(actions),
            4 * changes(side),
            4 * changes(gyro[:, :, None]),
            8 * residual,
            8 * yaw[:, :, None],
            4 * yaw_difference[:, :, None],
            8 * np.max(dev, axis=3),
            8 * np.min(dev, axis=3),
            8 * np.abs(changes(side)),
        ],
        axis=2,
        dtype=np.float32,
    )
    if a.shape[2] != CHANNELS or not np.isfinite(a).all():
        raise ValueError("signal feature layout")
    return a


def statistics(x):
    """Summarize checks for side mismatch, bias, delayed and frozen response.

    The first six positive metrics also define the historical thresholds.
    Additional features condition a discriminant on excitation and variation.
    """
    if (
        x.ndim != 3
        or x.shape[1:] != (20, CHANNELS)
        or not len(x)
        or not np.isfinite(x).all()
    ):
        raise ValueError("signal window")
    raw = x.astype(float, copy=False)
    speed = raw[:, :, 2:4]
    omega = raw[:, :, 4]
    response = raw[:, :, 10:12]
    yaw = raw[:, :, 12]
    turn = raw[:, :, 13]
    diff = raw[:, :, 14:18]
    activity = np.linalg.norm(raw[:, :, 7:10], axis=2)
    mismatch = np.linalg.norm(raw[:, :, 10:13], axis=2)
    # Ratios are damped at low excitation, where phase is not identifiable.
    a = raw[:, :, 5:7]
    b = raw[:, :, 7:9]
    denom = (a * a).sum((1, 2)) + 0.03
    corr = [(a[:, : 20 - i] * b[:, i:]).sum((1, 2)) / denom for i in range(3)]

    def pos(t):
        return np.abs(t.mean(1))

    return np.column_stack(
        [
            pos(diff).max(1),
            pos(yaw),
            pos(turn),
            mismatch.max(1),
            np.abs(response).mean((1, 2)),
            (mismatch[:, 10:] / (0.1 + activity[:, 10:])).max(1),
            pos(response).max(1),
            np.abs(yaw).mean(1),
            np.abs(turn).mean(1),
            np.max(abs(diff), axis=(1, 2)),
            np.std(diff, axis=1).max(1),
            np.abs(speed).mean((1, 2)),
            np.abs(omega).mean(1),
            np.abs(raw[:, :, 0] - raw[:, :, 1]).mean(1),
            np.abs(raw[:, :, 0] + raw[:, :, 1]).mean(1),
            np.mean(abs(a), axis=(1, 2)),
            activity.mean(1),
            activity.max(1),
            mismatch[:, :10].mean(1),
            mismatch[:, 10:].mean(1),
            *corr,
            abs((yaw * changes(omega)).mean(1)),
            abs((turn * changes(omega)).mean(1)),
            np.abs(changes(turn)).mean(1),
            np.abs(changes(yaw)).mean(1),
            np.log(0.001 + activity[:, -4:]).mean(1),
            np.log(0.001 + activity[:, -8:]).mean(1),
            np.min(np.abs(yaw), axis=1),
            np.max(np.abs(yaw), axis=1),
            np.min(np.abs(turn), axis=1),
            np.max(np.abs(turn), axis=1),
        ]
    )


def odds(logits):
    """Log mass ratio on the synthetic training mixture, never field odds."""
    if (
        logits.ndim != 2
        or logits.shape[1] != len(PRIMARY)
        or not np.isfinite(logits).all()
    ):
        raise ValueError("class scores")
    return np.logaddexp.reduce(logits[:, 1:].astype(float), axis=1) - logits[:, 0]


@dataclass(frozen=True)
class Checks:
    limits: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    mean: np.ndarray
    precision: np.ndarray
    normalizer: np.ndarray

    @classmethod
    def fit(cls, table, labels, *, shrink=0.04):
        if (
            table.ndim != 2
            or labels.shape != (len(table),)
            or not np.isfinite(table).all()
            or not np.isin(labels, np.arange(len(PRIMARY))).all()
            or not 0 < shrink <= 1
        ):
            raise ValueError("comparison examples")
        counts = np.array([np.sum(labels == j) for j in range(len(PRIMARY))])
        if counts.min() < 32:
            raise ValueError("need all primary classes")
        # A high percentile scales the six checks. A separate healthy
        # calibration split supplies the actual decision thresholds.
        limits = np.maximum(1e-5, np.percentile(table[labels == 0, :6], 99, axis=0))
        center = table.mean(0)
        scale = np.maximum(table.std(0), 1e-4)
        x = (table - center) / scale
        mean = []
        precision = []
        normalizer = []
        for j in range(len(PRIMARY)):
            subset = x[labels == j]
            m = subset.mean(0)
            delta = subset - m
            cov = delta.T @ delta / len(subset)
            # Class-wise shrinkage regularizes poorly excited directions.
            diagonal = np.diag(np.maximum(np.diag(cov), 0.01))
            target = (1 - shrink) * cov + shrink * diagonal
            sign, logdet = np.linalg.slogdet(target)
            if sign <= 0:
                raise ValueError("invalid feature covariance")
            precision.append(np.linalg.solve(target, np.eye(len(m))))
            normalizer.append(-0.5 * logdet)
            mean.append(m)
        return cls(
            limits,
            center,
            scale,
            np.stack(mean),
            np.stack(precision),
            np.array(normalizer),
        )

    def scores(self, table):
        if (
            table.ndim != 2
            or table.shape[1] != len(self.center)
            or not np.isfinite(table).all()
        ):
            raise ValueError("summary dimensions")
        tests = np.max(table[:, :6] / self.limits, axis=1)
        z = (table - self.center) / self.scale
        logits = []
        for m, p, v in zip(self.mean, self.precision, self.normalizer, strict=True):
            d = z - m
            logits.append(v - 0.5 * ((d @ p) * d).sum(1))
        return dict(residual=tests, discriminant=odds(np.stack(logits, axis=1)))
