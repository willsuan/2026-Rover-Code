"""Dimensionless local-rate features shared by the fit and portable reader."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from . import signals as S

WIDTH = 32
DILATIONS = (1, 2, 4, 8)
HIDDEN = 32
HISTORY = 1 + sum(DILATIONS) + len(S.PRIOR) - 1


@dataclass(frozen=True)
class Batch:
    original: np.ndarray
    reflected: np.ndarray
    anchor: np.ndarray


def columns(x: S.Evidence):
    """Include disagreement modes while keeping unavailable wheels inaccessible."""
    n, t = x.u.shape[:2]
    z = S.sensors(x)
    side = z.mean(3)
    v = side.mean(2)
    spin = (side[..., 1] - side[..., 0]) / S.TRACK
    residual = spin - x.omega
    # Mirror has the same inner order front / middle / rear.
    end = z[..., -1] - z[..., 0]
    middle = (
        z[..., 1] - 0.5 * (z[..., 0] + z[..., 2])
        if x.mode == "six"
        else np.zeros_like(side)
    )
    span = np.ptp(z, axis=3)
    turn = x.u[..., 1] - x.u[..., 0]
    total = x.u.mean(2)
    slip = total - v
    obs = np.stack(
        (
            v,
            spin,
            x.omega,
            residual,
            slip,
            total,
            turn,
            v * abs(x.omega),
            v * abs(spin),
            v * x.omega,
            abs(v) * x.omega,
            v * abs(residual),
            x.omega * abs(residual),
            residual * abs(x.omega),
            v * v,
            v * residual,
            abs(v),
            abs(x.omega),
            abs(residual),
            abs(slip),
        ),
        axis=2,
    )
    status = np.zeros((n, t, len(S.MODES)), np.float32)
    status[..., S.MODES.index(x.mode)] = 1.0
    out = np.concatenate(
        (obs, 7 * end, 7 * middle, 7 * span, side - x.u, status), axis=2
    )
    if out.shape != (n, t, WIDTH) or not np.isfinite(out).all():
        raise ValueError("invalid local features")
    return out.clip(-6.0, 6.0).astype(np.float32, copy=False), v


def prepare(x: S.Evidence):
    a, v = columns(x)
    b, _ = columns(x.mirrored())
    return Batch(a, b, v.astype(np.float32, copy=False))


def combine(batch: Batch, projected):
    if projected.shape != (*batch.anchor.shape, 2):
        raise ValueError("residual shape")
    y = projected.astype(np.float32, copy=True)
    y[..., 0] += batch.anchor
    return y
