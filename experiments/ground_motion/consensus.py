"""Bounded-influence estimates of stationary plane disparity.

Synthetic mounting diagnostic. Support and residual statistics are in pixels.
The calibration transform remains fixed throughout.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np
from stereo_quality.data import Images
from . import rig_check as rig


@lru_cache(maxsize=1)
def centers():
    rays, idx = rig.grid()[2:]
    n = np.bincount(idx)
    if len(n) != 91 or np.any(n != 96):
        raise ValueError("unexpected tile geometry")
    m = np.column_stack([np.bincount(idx, g) / n for g in rays.T])
    m.flags.writeable = False
    return m


def tile_system(jacobian, residual, weight):
    """Linearized brightness system after eliminating each tile's own bias."""
    idx = rig.grid()[3]

    def total(v):
        return np.bincount(idx, weight * v)

    x, y = jacobian[:, 2:4].T
    n = np.bincount(idx, weight) + 1.0e-7
    sx, sy, se = total(x), total(y), total(residual)
    xx = total(x * x) - sx * sx / n
    yy = total(y * y) - sy * sy / n
    xy = total(x * y) - sx * sy / n
    xe = total(x * residual) - sx * se / n
    ye = total(y * residual) - sy * se / n
    return xx, xy, yy, xe, ye


def step(q, initial, derivatives, residual, weight, scale):
    x, b, y, r, s = tile_system(derivatives, residual, weight)
    # Eliminate independent horizontal shifts before estimating a single
    # vertical offset. A near-horizontal edge must not fix both coordinates.
    lift = y - b * b / (x + 1e-4)
    rhs = s - b * r / (x + 1e-4)
    vy = -rhs / (lift + 1e-4)
    difference = np.square(vy - np.median(vy)) / (0.05**2 + scale**2 / (lift + 1e-4))
    influence = 1 / (1 + difference) / (lift + 130.0)
    dy = float(-(influence @ rhs) / (influence @ lift + 1.0e-7))
    adjustment = -(r + b * dy) / (x + 1.0e-5)
    m = centers().copy()
    f = rig.profile.load()[1].calibration.f_px
    m[:, 0] += 0.5 * (m @ q[:3]) / f
    m[:, 1] -= 0.5 * q[3] / f

    delta = np.array([0.0, 0.0, np.median(adjustment)])
    penalty = np.diag([0.4, 1.0, 0.002])
    for wide in (True, False, False):
        width = 0.14 if wide else 0.05
        noise = 1.0 if wide else 0.6
        error = (m @ delta - adjustment) ** 2
        strength = 1 / (1 + error / (width**2 + noise * scale**2 / (x + 1.0e-6)))
        vote = strength * x / (x + 125.0)
        gram = (m.T * vote) @ m + penalty
        target = m.T @ (vote * adjustment) + penalty @ (initial - q[:3])
        delta = np.linalg.solve(gram, target)

    # Re-estimate gain and offset using the same tile votes.
    w = weight * vote[rig.grid()[3]]
    remains = residual + derivatives[:, :3] @ delta + derivatives[:, 3] * dy
    coeff = derivatives[:, 4:]
    photometric = -np.linalg.solve(
        (coeff.T * w) @ coeff + np.eye(2) * 1e-5, coeff.T @ (w * remains)
    )
    return np.r_[delta, dy, photometric]


def align(pair, initial):
    q = np.r_[initial, 0.0, 1.0, 0.0]
    for sigma, scale in ((1.4, 7.0), (0.7, 3.0)):
        a, b = rig.channels(pair.left, sigma), rig.channels(pair.right, sigma)
        for i in range(3):
            e, J, left = rig.jacobian(a, b, q)
            w = 1.0 / (1.0 + (e / scale) ** 2)
            q += 0.85 * step(q, initial, J, e, w, scale)
            if (
                not np.isfinite(q).all()
                or abs(q[3]) > 2.5
                or not 0.45 < q[4] < 1.8
                or abs(q[5]) > 45
            ):
                raise rig.Insufficient("brightness or alignment")
    texture = np.linalg.eigvalsh(J[:, 2:4].T @ J[:, 2:4] / len(e))
    if min(texture) < 1.15**2 or np.std(left) < 7.0:
        raise rig.Insufficient("weak texture")
    effective = rig.reweight(w, e, J[:, 2], scale)
    if np.median(abs(e)) > 0.19 * np.std(left) or effective.mean() < 0.22:
        raise rig.Insufficient("poor correspondence")
    return q


def vote(image, up):
    if type(image) is not Images or image.camera != rig.profile.load()[1].calibration:
        raise ValueError("camera profile")
    start = rig.nominal(up)
    rays = rig.grid()[2]
    if (rays @ start).min() < 1:
        raise ValueError("insufficient floor in nominal crop")
    known = tuple(map(float, start))
    try:
        q = align(image, start)
        if (rays @ q[:3]).min() < 0.5:
            raise rig.Insufficient("plane geometry")
    except rig.Insufficient as exc:
        return rig.Result(None, known, None, None, None, str(exc))
    d = rig.rms(q[:3] - start)
    return rig.Result(
        tuple(map(float, q[:3])), known, d, float(q[3]), math.hypot(d, q[3]), ""
    )


def residual(z):
    if z.plane is None or z.vertical_px is None:
        raise ValueError("uninformative observation")
    return np.r_[np.subtract(z.plane, z.expected), z.vertical_px]


@dataclass(frozen=True)
class Metric:
    location: np.ndarray
    cholesky: np.ndarray

    def __post_init__(self):
        a, b = self.location, self.cholesky
        if (
            a.shape != (4,)
            or b.shape != (4, 4)
            or not np.isfinite(a).all()
            or not np.isfinite(b).all()
            or not np.array_equal(b, np.tril(b))
            or np.diag(b).min() < 1.0e-4
            or np.linalg.cond(b) > 1.0e4
        ):
            raise ValueError("invalid metric")
        a.flags.writeable = False
        b.flags.writeable = False

    def score(self, obs):
        if obs.plane is None:
            return None
        return float(
            np.linalg.norm(
                np.linalg.solve(self.cholesky, residual(obs) - self.location)
            )
        )

    def data(self):
        return dict(location=self.location.tolist(), cholesky=self.cholesky.tolist())

    @classmethod
    def fit(cls, observations):
        points = [residual(z) for z in observations if z.plane is not None]
        x = np.asarray(points)
        if len(x) < 80 or not np.isfinite(x).all():
            raise ValueError("insufficient ordinary views")
        center = np.median(x, axis=0)
        sigma = 1.4826 * np.median(abs(x - center), axis=0)
        floor = np.array([0.025, 0.05, 0.025, 0.015])
        factor = np.diag(np.maximum(sigma, floor))
        for _ in range(8):
            d = np.linalg.norm(np.linalg.solve(factor, (x - center).T), axis=0)
            weight = np.minimum(1.0, 2.75 / np.maximum(d, 1e-6)) ** 2
            weight /= weight.sum()
            center = weight @ x
            diff = x - center
            cov = (diff.T * weight) @ diff + np.diag(floor**2)
            factor = np.linalg.cholesky(cov)
        return cls(center, factor)
