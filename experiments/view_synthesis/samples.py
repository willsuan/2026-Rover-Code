"""Visible source points and a local epipolar cost volume.

Only the current left/right images enter this module. Each cost is evaluated
at a *constant* candidate disparity across the patch, including depth edges.
"""

from __future__ import annotations
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from stereo_quality.data import Images, Stereo
from stereo_quality.matcher import match


MIN_DISPARITY = 2
RADIUS = 3
SHIFTS = np.arange(-2, 3, dtype=np.int32)
MAX_CORRECTION = 1.0
STATIC = (
    "d",
    "phase",
    "cycle_px",
    "pixel",
    "texture",
    "horizontal",
    "vertical",
    "gradient_x",
    "gradient_y",
    "local_min",
    "local_max",
    "support",
    "difference",
    "ncc_peak",
    "curvature",
) + tuple(
    f"{prefix}_{j}"
    for prefix in ("correlation", "detail", "right_sigma")
    for j in SHIFTS
)
MOTION = (
    "sensitivity_x",
    "sensitivity_y",
    "sensitivity",
    "change_rate",
    "scale",
    "flow",
)


@dataclass(frozen=True)
class Surface:
    camera: Stereo
    xy: np.ndarray  # left pixel coordinates, xy
    features: np.ndarray  # includes base disparity and source intensity
    delta: np.ndarray  # analytic subpixel competitor relative to base

    def __len__(self):
        return len(self.xy)

    @property
    def d(self):
        return self.features[:, 0]

    @property
    def intensity(self):
        return self.features[:, 3]

    def subset(self, keep):
        return Surface(
            self.camera, self.xy[keep], self.features[keep], self.delta[keep]
        )


def eligible(cam, pair, every):
    """Keep a common support for every contender, including neural variants."""
    if type(every) is not int or not 1 <= every <= 32:
        raise ValueError("point spacing")
    # Need radius around the central match plus the epipolar shifts.
    y, x = np.mgrid[
        RADIUS : cam.height - RADIUS : every, RADIUS : cam.width - RADIUS : every
    ]
    d = pair.disparity[y, x]
    ok = pair.valid[y, x] & (pair.error[y, x] <= 1.0) & (d >= MIN_DISPARITY)
    ok &= (d + cam.offset_px > MAX_CORRECTION + 0.5) & (x - np.rint(d) >= RADIUS + 2)
    ok &= d < min(cam.span, 96) - 1.5
    return x[ok].astype(np.int32), y[ok].astype(np.int32)


def stats(p):
    mu = p.mean(axis=1, keepdims=True)
    centered = p - mu
    sigma = np.sqrt(np.mean(centered**2, axis=1))
    return centered, sigma


def volume(a, b, x, y, centre):
    """5x5 normalized costs, intensity and contrast at the projected centre."""
    r = 2
    v, u = np.mgrid[-r : r + 1, -r : r + 1].astype(np.int32)
    yy = y[:, None] + v.reshape(1, -1)
    xx = x[:, None] + u.reshape(1, -1)
    left, sigma = stats(a[yy, xx].astype(np.float32))
    corr, detail, gain = [], [], []
    right = xx - centre[:, None]
    for j in SHIFTS:
        patch = b[yy, right - j].astype(np.float32)
        residual, s = stats(patch)
        corr.append(np.mean(left * residual, axis=1) / np.maximum(sigma * s, 1.0))
        detail.append(residual[:, 12])
        gain.append(s)
    return sigma, np.column_stack(corr), np.column_stack(detail), np.column_stack(gain)


def curve(scores, phase):
    """A strong fixed comparator. Accept a concave local peak only."""
    a, m, b = scores[:, 1:4].T
    curvature = 2 * m - a - b
    peak = (m >= a) & (m >= b) & (m >= 0.6) & (curvature > 0.03)
    shift = (b - a) * 0.5 / np.maximum(curvature, 0.03)
    return np.where(peak, np.clip(shift - phase, -1, 1), 0.0), curvature


def describe(images, pair, x, y):
    """Coordinates must be valid points from eligible()."""
    a, b = images.left, images.right
    d = pair.disparity[y, x]
    centre = np.rint(d).astype(np.int32)
    phase = d - centre.astype(np.float32)
    sigma, costs, detail, gain = volume(a, b, x, y, centre)
    delta, curv = curve(costs, phase)
    good = pair.valid & (pair.error <= 1.0)
    # Invalid neighbours contribute no new range information.
    low = cv.erode(np.where(good, pair.disparity, 1e4), np.ones((5, 5), np.uint8))
    high = cv.dilate(np.where(good, pair.disparity, 0), np.ones((5, 5), np.uint8))
    support = cv.blur(good.astype(np.float32), (5, 5))
    px = a[y, x].astype(np.float32)
    xm, xp = (a[y, x + j].astype(np.float32) for j in (-1, 1))
    ym, yp = (a[y + j, x].astype(np.float32) for j in (-1, 1))
    features = np.column_stack(
        (
            d,
            phase,
            pair.error[y, x],
            px,
            sigma,
            2 * px - xm - xp,
            2 * px - ym - yp,
            (xp - xm) * 0.5,
            (yp - ym) * 0.5,
            np.minimum(d - low[y, x], 4),
            np.minimum(high[y, x] - d, 4),
            support[y, x],
            px - b[y, x - centre],
            costs.max(axis=1),
            curv,
            costs,
            detail,
            gain,
        )
    ).astype(np.float32, copy=False)
    if features.shape != (len(x), len(STATIC)) or not np.isfinite(features).all():
        raise ValueError("surface features")
    points = np.column_stack((x, y)).astype(np.float32)
    return Surface(
        images.camera, points, features, delta.astype(np.float32, copy=False)
    )


def surface(images: Images, *, every=1, sample=None, rng=None):
    if sample is not None and (
        type(sample) is not int or not 1 <= sample <= 1_000_000 or rng is None
    ):
        raise ValueError("surface sampling")
    pair = match(images, "three", cap=96)
    x, y = eligible(images.camera, pair, every)
    if sample is not None and len(x) > sample:
        ids = rng.choice(len(x), size=sample, replace=False)
        x, y = x[ids], y[ids]
    return describe(images, pair, x, y)
