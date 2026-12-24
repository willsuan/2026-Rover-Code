"""Forward splatting, depth competition and explicit missing image support."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from . import projection
from .predict import conventional
from .samples import Surface

FIXED = ("stereo", "smooth", "correlation")


@dataclass(frozen=True)
class Image:
    gray: np.ndarray
    weight: np.ndarray

    @property
    def seen(self):
        return self.weight >= 0.1


@dataclass(frozen=True)
class Landing:
    xy: np.ndarray
    disparity: np.ndarray


def landing(s: Surface, q, e):
    """Positive inverse depth times fB in the query camera."""
    p = q.at(e.delta)
    disparity = (s.d + s.camera.offset_px + e.delta) / (
        q.scale * (1.0 + q.rate * e.delta)
    )
    return Landing(p, disparity)


def splat(shape, points, mean):
    """Bilinearly distribute each visible sample to nearby integer pixel centres.

    Suppress far layers using the largest projected fB/z per cell. A subpixel
    footprint with negligible support cannot knock out a complete foreground.
    The returned mask, not a display fill, defines observed pixels.
    """
    h, w = shape
    p, inv = points.xy, points.disparity
    n = len(mean)
    if (
        type(h) is not int
        or type(w) is not int
        or not (1 <= w <= 2048 and 1 <= h <= 1536)
        or p.shape != (n, 2)
        or inv.shape != (n,)
        or mean.shape != (n,)
        or any(not np.isfinite(a).all() for a in (p, inv, mean))
        or np.any(inv <= 0)
        or np.any((mean < 0) | (mean > 255))
        or np.any(p < 0)
        or np.any(p >= [w - 1, h - 1])
    ):
        raise ValueError("invalid projected sample")
    ij = p.astype(np.int32)
    x, y = ij.T
    du, dv = (p - ij.astype(np.float32)).T
    base = x + y * w
    index = np.concatenate((base, base + 1, base + w, base + w + 1))
    wt = np.concatenate(((1 - du) * (1 - dv), du * (1 - dv), (1 - du) * dv, du * dv))
    depth = np.tile(inv, 4)
    values = np.tile(mean, 4)
    size = w * h
    nearest = np.zeros(size, dtype=np.float32)
    np.maximum.at(nearest, index, np.where(wt >= 0.04, depth, 0))
    z = nearest[index]
    good = (z > 0) & (depth >= z - np.maximum(1.5, 0.035 * z))
    wt[~good] = 0
    total = np.bincount(index, weights=wt, minlength=size).astype(np.float32)
    sums = np.bincount(index, weights=wt * values, minlength=size).astype(np.float32)
    gray = np.divide(
        sums, total, out=np.full(size, np.nan, dtype=np.float32), where=total >= 0.1
    )
    return Image(gray.reshape(shape), total.reshape(shape))


def projectable(s, pose):
    q = projection.project(s, pose)
    return s.subset(q.visible), q.subset(q.visible)


def estimates(s, q, models):
    if len(s) != len(q) or not np.all(q.visible):
        raise ValueError("projection not bounded")
    x = np.column_stack((s.features, q.motion))
    return {
        "stereo": conventional(x, 0),
        "smooth": conventional(x, 0, smooth=0.25),
        "correlation": conventional(x, s.delta, smooth=0.25),
        **{k: model.predict(x) for k, model in models.items()},
    }


def synthesize(s, q, estimate):
    """Rasterize one predicted exposure. The later frame has no argument."""
    return splat(s.camera.shape, landing(s, q, estimate), estimate.mean)
