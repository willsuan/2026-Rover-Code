"""Dual-camera color agreement on a low horizontal slab.

An additional veto only. The output cannot supply a target or depth return.
"""

from __future__ import annotations

from dataclasses import dataclass
import cv2 as cv
import numpy as np

from grip_depth.proposal import D
from low_obstacles import geometry as G
from near_surface.measure import inputs
from . import rays

PITCH = 0.002
HEIGHT = 0.007
SIDES = np.arange(0.025, 0.048, PITCH)
X, Y = np.meshgrid(PITCH * np.arange(-43, 44), np.r_[-SIDES[::-1], SIDES])


def response(rgb, reference):
    """Signed local brightness residual and two opponent-color coordinates."""
    image = rgb.mean(0, dtype=np.float32)
    r, g, b = np.moveaxis(image, -1, 0)
    gray = (r + g + b) / 3
    chroma = np.stack(((r - g) / np.sqrt(2.0), (r + g - 2 * b) / np.sqrt(6.0)), axis=-1)
    high = gray - cv.GaussianBlur(gray, (5, 5), 1.1)
    values = np.concatenate((high[..., None], chroma), axis=-1)
    if reference.sum() < 500:
        raise ValueError("insufficient table color")
    sample = values[reference]
    center = np.median(sample, axis=0)
    spread = 1.4826 * np.median(np.abs(sample - center), axis=0)
    return (values - center) / np.maximum(spread, 1.25)


def measure(v, rgb, z, frame, grid):
    q = rays.observe(z, v.image.focal, v.rig)
    height = q.height(q.values)
    valid = (q.count >= 2) & (np.abs(height) < 0.020)
    source = response(rgb, q.valid & (np.abs(height) < 0.012))
    camera = grid @ v.rig.rotation.T + v.rig.translation
    u, w = np.moveaxis(
        np.rint(79.5 + v.image.focal * camera[..., :2] / camera[..., 2:]).astype(int),
        -1,
        0,
    )
    if u.min() < 2 or w.min() < 2 or u.max() >= 158 or w.max() >= 158:
        raise ValueError("projected corridor outside view")
    # Do not associate the color of the tool with a lower surface hidden
    # behind it. Check where each sightline crosses the nominal shaft top.
    origin = -v.rig.translation @ v.rig.rotation
    direction = (D[w, u] * [1 / v.image.focal, 1 / v.image.focal, 1]) @ v.rig.rotation
    top = origin + direction * ((0.032 - origin[2]) / direction[..., 2:])
    _, side = frame.coordinates(top[..., 0] + 0.500, top[..., 1] + 0.083)
    sample = height[q.valid & (np.abs(height) < 0.015)]
    median = np.median(sample)
    scale = max(0.0035, 1.4826 * np.median(abs(sample - median)))
    return (
        source[w, u],
        valid[w, u] & (np.abs(side) > 0.019),
        (height[w, u] - median) / scale,
    )


@dataclass(frozen=True)
class Evidence:
    frame: G.Basis
    scores: np.ndarray
    observed: np.ndarray

    def __post_init__(self):
        if (
            self.scores.shape != (*X.shape, 2)
            or self.observed.shape != X.shape
            or not np.isfinite(self.scores).all()
            or self.observed.dtype != bool
            or (self.scores < 0).any()
            or self.scores[~self.observed].any()
        ):
            raise ValueError("invalid color evidence")

    def strip(self, reading):
        x, y = self.frame.table(X, Y)
        a, b = G.Basis(*reading.point[:2], reading.angle).coordinates(x, y)
        area = (np.abs(a) <= 0.025) & (np.abs(b) >= 0.022) & (np.abs(b) <= 0.048)
        if any(
            (area & (b * sign > 0)).sum() < 150
            or self.observed[area & (b * sign > 0)].mean() < 0.4
            for sign in (-1, 1)
        ):
            raise ValueError("unobserved paired color")
        return area

    def corridor(self, reading):
        area = self.strip(reading)
        color, joint = np.max(self.scores[area], axis=0)
        return dict(appearance=float(color), corroborated=float(joint))


def observe(pair, rgb, z):
    inputs(pair, rgb, z)
    frame = G.reference(pair)
    x, y = frame.table(X, Y)
    grid = np.stack((x - 0.500, y - 0.083, np.full_like(x, HEIGHT)), axis=-1)
    (a, u, h0), (b, v, h1) = [
        measure(obs, rgb[i], z[i], frame, grid) for i, obs in enumerate(pair)
    ]
    seen = u & v
    # Magnitude of the weaker signature times the positive cosine.
    # Single-view edges cannot supply a larger paired response on their own.
    denominator = np.maximum(np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1))
    stationary = np.maximum(0, (a * b).sum(axis=-1)) / np.maximum(1e-6, denominator)
    # An edge may be faint against one view's background. Retain a strong
    # single-view signature only up to the sum of the two height scores.
    # A low return in the other view reduces this evidence.
    corroborated = np.maximum(stationary, np.minimum(denominator, h0 + h1))
    scores = np.stack((stationary, corroborated), axis=-1)
    return Evidence(frame, np.where(seen[..., None], scores, 0), seen)
