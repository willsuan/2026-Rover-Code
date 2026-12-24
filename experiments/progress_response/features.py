"""Candidate-prefix-only controls and invariant summaries of observed progress."""

from __future__ import annotations
from dataclasses import dataclass

import numpy as np
from rover_dynamics.motion import integrate
from visual_response import window

PAST = 20
FUTURE = 20
STEREO = 17
WIDTH = 27
PLAN = 12
TYPES = ("direct", "persistence", "ground")
HIDDEN = 24
SEEDS = (76148, 93172, 35716)


def finite(x, shape, bound):
    if (
        type(x) is not np.ndarray
        or x.shape != shape
        or x.dtype.kind != "f"
        or not np.isfinite(x).all()
        or np.max(np.abs(x)) > bound
    ):
        raise ValueError("invalid motion measurement")


def channels(u, measured, local, available, ground=None):
    """Each row is an instantaneous measurement. No cumulative pose or timestamp."""
    shape = u.shape[:2]
    if len(shape) != 2 or not all(shape):
        raise ValueError("missing history")
    finite(u, (*shape, 2), 1.20001)
    finite(measured, (*shape, 3), 12.0)
    finite(local, (*shape, 2), 10.0)
    if available.shape != shape or available.dtype != bool:
        raise ValueError("missing exposure flag")
    drive = u.mean(-1)
    turn = u[..., 1] - u[..., 0]
    x, y, w = np.moveaxis(measured, -1, 0)
    v = local[..., 0]
    # Reflection keeps the forward axis, swaps side requests and negates
    # lateral speed and yaw. Preserve direction of forward motion.
    difference = v - x
    values = [
        drive,
        v,
        x,
        abs(turn),
        abs(w),
        w * turn,
        10 * abs(y),
        10 * abs(local[..., 1]),
        4 * (drive - v),
        4 * (drive - x),
        4 * difference,
        abs(drive),
        abs(x),
        abs(difference) * 4,
        available.astype("f4"),
        np.maximum(0.0, difference) / (np.abs(v) + 0.12),
        x / (np.abs(v) + 0.12),
    ]
    if ground is None:
        values.extend([np.zeros(shape, dtype="f4")] * (WIDTH - STEREO))
    else:
        finite(ground, (*shape, 20), 1e6)
        ok = ground[..., 0]
        z = ground[..., 1]
        if not np.isin(ok, (0.0, 1.0)).all() or np.any(ground[ok == 0]):
            raise ValueError("unsupported ground measurement")
        values.extend(
            [
                feature * ok
                for feature in (
                    ok,
                    z,
                    abs(ground[..., 2]) * 10,
                    ground[..., 3] * 50,
                    abs(v - z) * 4,
                    4 * (x - z),
                    ground[..., 8] / 4,
                    ground[..., 9] * 2,
                    ground[..., 10] * 6,
                    ground[..., 18] * 2,
                )
            ]
        )
    a = np.stack(values, axis=-1)
    if a.shape != (*shape, WIDTH):
        raise ValueError("wrong number of channels")
    return a.clip(-6.0, 6.0).astype("f4")


def masked(values, kind):
    if kind not in TYPES or values.ndim != 3 or not len(values):
        raise ValueError("unknown progress model")
    finite(values, (len(values), PAST, WIDTH), 6.00001)
    if kind == "ground":
        return values
    x = values.copy()
    x[..., STEREO:] = 0
    return x


def proposals(history, plan, twist):
    """No future measurements. The supplied twists are predictions only."""
    window.check(plan, len(history))
    n, t = plan.shape[:2]
    if t > FUTURE or history.shape[1:] != (PAST, WIDTH):
        raise ValueError("forecast horizon")
    finite(twist, (n, t, 3), 20.0)
    drive = plan.mean(-1)
    turn = plan[..., 1] - plan[..., 0]
    vx, vy, w = np.moveaxis(twist, -1, 0)
    start = np.broadcast_to(history[:, -1, 0:1], (n, 1))
    dt = np.arange(1, t + 1, dtype="f4") / FUTURE
    scale = np.broadcast_to(dt, (n, t))
    distance = np.cumsum(np.abs(vx), axis=1) * 0.1
    return (
        np.stack(
            (
                drive,
                abs(turn),
                vx,
                10 * abs(vy),
                abs(w),
                w * turn,
                4 * (drive - vx),
                np.diff(drive, axis=1, prepend=start),
                drive - start,
                scale,
                distance,
                abs(drive),
            ),
            axis=-1,
        )
        .clip(-6.0, 6.0)
        .astype("f4")
    )


def decay(history, steps):
    """A fixed half-second history and an exponential return to free motion."""
    local = history[:, -5:, 1]
    measured = history[:, -5:, 2]
    weight = history[:, -5:, 14] * (local > 0.15)
    expected = (weight * local).sum(1)
    gap = (weight * (local - measured)).sum(1)
    fraction = np.clip(gap / np.maximum(expected, 0.30), 0.0, 1.0)
    return fraction[:, None] * np.exp(-np.arange(1, steps + 1)[None] / 10.0)


def correct(twist, loss):
    if (
        twist.shape[:2] != loss.shape
        or not np.isfinite(loss).all()
        or np.any((loss < 0.0) | (loss > 1.0))
    ):
        raise ValueError("invalid predicted attenuation")
    value = twist.copy()
    value[..., 0] -= np.maximum(0.0, value[..., 0]) * loss
    return value


@dataclass(frozen=True)
class Forecast:
    attenuation: np.ndarray
    scale: np.ndarray
    twist: np.ndarray

    @property
    def path(self):
        return integrate(self.twist)
