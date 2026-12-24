"""A bounded-memory single-camera observer. Gaps break image continuity."""

from __future__ import annotations

import numpy as np
from rover_replay.records import natural
from visual_motion import imu

from . import plane as G

# available, vx,vy,vertical delta,initial xyz,brightness ratio, median error,
# stationary cost, search margin, normal condition, pixels, prior xyz, and
# photometric structure (std, gradient rms, coherence and horizontal fraction).
WIDTH = 20


def guide(result, angle):
    if result is None:
        return np.zeros(3)
    c, s = np.cos(angle), np.sin(angle)
    x, y = result.shift[:2]
    return np.array(
        [c * x + s * y, np.clip(0.25 * (c * y - s * x), -0.006, 0.006), 0.0]
    )


def describe(current, config):
    v, gx, gy = (
        current.differential[config.first_row : config.stop_row : 2, 5:-5:2]
        .reshape(-1, 3)
        .astype(float)
        .T
    )
    xx, yy, xy = (gx * gx).mean(), (gy * gy).mean(), (gx * gy).mean()
    strength = xx + yy + 1e-6
    return (
        v.std(),
        np.sqrt(strength),
        np.hypot(xx - yy, 2 * xy) / strength,
        xx / strength,
    )


def pack(result, prior, info):
    return np.asarray(
        [
            1.0,
            *result.velocity,
            result.shift[2],
            *result.seed,
            result.gain,
            result.residual,
            result.zero_residual,
            result.ambiguity,
            result.conditioning,
            result.count,
            *prior,
            *info,
        ],
        dtype="f4",
    )


class Observer:
    def __init__(self, mount, first, *, config=G.Assumption()):
        self.geometry = G.Geometry(mount, config)
        self.prior = np.zeros(3)
        self.frame = None if first is None else G.image(first, self.geometry.cam)
        self.count = 0
        self.invalid = False

    def update(self, index, pixels, rotation):
        if self.invalid:
            raise ValueError("aborted camera drive")
        self.invalid = True
        if natural(index, 1) != self.count + 1 or not isinstance(
            rotation, imu.Interval
        ):
            raise ValueError("missing rotation or exposure")
        before = self.frame
        self.frame = None if pixels is None else G.image(pixels, self.geometry.cam)
        self.count = index
        previous = self.prior
        self.prior = np.zeros(3)
        if self.frame is None or before is None:
            self.invalid = False
            return np.zeros(WIDTH, "f4"), "missing"
        try:
            output = self.geometry.align(before, self.frame, rotation, guide=previous)
        except G.Lost as reason:
            self.invalid = False
            return np.zeros(WIDTH, "f4"), str(reason)
        values = pack(output, previous, describe(self.frame, self.geometry.config))
        if not np.isfinite(values).all() or values.shape != (WIDTH,):
            raise ValueError("nonfinite motion measurements")
        self.prior = guide(output, rotation.angle)
        self.invalid = False
        return values, ""


def validate(x):
    if (
        x.dtype != np.float32
        or x.shape[-1] != WIDTH
        or not np.isfinite(x).all()
        or not np.isin(x[..., 0], [0, 1]).all()
        or x[x[..., 0] == 0].any()
        or np.max(abs(x[..., 1:3])) > 1.71
        or np.max(abs(x[..., 3:7])) > 0.171
        or np.min(x[..., 7:13]) < 0
        or np.max(x[..., 11]) > 1e6
        or np.max(abs(x[..., 14])) > 0.006001
        or x[..., 15].any()
        or np.min(x[..., 16:]) < 0
        or np.max(x[..., 18:]) > 1.0001
    ):
        raise ValueError("invalid planar evidence")
