"""Stereo disparity at fixed left features. No motion estimate or other views."""

from __future__ import annotations

import cv2
import numpy as np

RADIUS = 5
U, V = np.meshgrid(
    np.arange(-RADIUS, RADIUS + 1, dtype="f4"),
    np.arange(-RADIUS, RADIUS + 1, dtype="f4"),
)
U = U.ravel()
V = V.ravel()
WEIGHT = np.exp(-(U**2 + V**2) / 24.0).astype(float)


def inside(image, points, d):
    size = RADIUS + 3
    h, w = image.shape
    x, y = points.T
    return (x - d >= size) & (x < w - size) & (y >= size) & (y < h - size) & (d > 1.5)


def flow(a, b, points, initial):
    q, success, error = cv2.calcOpticalFlowPyrLK(
        a,
        b,
        points.astype("f4"),
        initial.astype("f4"),
        winSize=(11, 11),
        maxLevel=0,
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
        criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 18, 0.002),
        minEigThreshold=1.0e-4,
    )
    return q.astype(float), success.ravel().astype(bool) & (error.ravel() < 16)


def bidirectional(pair, p, d):
    if not len(d):
        return d, d, np.zeros(0, bool)
    q = p - np.column_stack((d, np.zeros(len(d))))
    b, ok = flow(pair.left, pair.right, p, q)
    a, also = flow(pair.right, pair.left, q, p)
    u = b - p
    v = q - a
    dx, dy = (0.5 * (u + v)).T
    good = (
        inside(pair.left, p, d)
        & ok
        & also
        & np.isfinite(dx)
        & np.isfinite(dy)
        & (abs(dx + d) < 0.8)
        & (abs(dy) < 0.75)
        & (np.linalg.norm(u - v, axis=1) < 0.4)
        & (-dx > 1.5)
    )
    return np.where(good, -dx, d), np.where(good, dy, 0.0), good


def prepare(gray, sigma):
    a = cv2.GaussianBlur(gray.astype("f4"), (0, 0), sigma)
    return cv2.merge(
        (
            a,
            cv2.Sobel(a, cv2.CV_32F, 1, 0, scale=0.125),
            cv2.Sobel(a, cv2.CV_32F, 0, 1, scale=0.125),
        )
    )


class Surface:
    """Cache the two blur scales and gradients, never any other image."""

    def __init__(self, pair):
        self.pair = pair
        self.layers = []

    def layer(self, k):
        if len(self.layers) <= k:
            sigma = (1.0, 0.55)[k]
            self.layers.append(
                tuple(
                    prepare(image, sigma) for image in (self.pair.left, self.pair.right)
                )
            )
        return self.layers[k]


def sample(layer, x, y):
    return cv2.remap(
        layer,
        x.astype("f4"),
        y.astype("f4"),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype(float)


def estimate(surface, p, d):
    """Refine center disparity, x/y slopes, vertical shift, gain and offset."""
    n = len(d)
    if not n:
        return d, d, np.zeros(0, bool)
    keep = inside(surface.pair.left, p, d)
    x = p[:, 0, None] + U
    y = p[:, 1, None] + V
    z = np.zeros((n, 6))
    z[:, 0] = d
    z[:, 4] = 1.0
    ridge = np.array([15.0, 1800.0, 1800.0, 180.0, 80.0, 0.15])
    ref = z.copy()
    for scale in (0, 1):
        left, right = surface.layer(scale)
        target = sample(left, x, y)[..., 0]
        center = target.mean(1, keepdims=True)
        target -= center
        for _ in range(3):
            a, b, c, e, g, h = z.T[:, :, None]
            values = sample(right, x - a - b * U - c * V, y + e)
            q = values[..., 0] - center
            residual = target - g * q - h
            weight = WEIGHT / (1.0 + (residual / (12 if scale == 0 else 8)) ** 2)
            dx = -g * values[..., 1]
            j = np.stack(
                (dx, dx * U, dx * V, g * values[..., 2], q, np.ones_like(q)), axis=2
            )
            jt = j.transpose(0, 2, 1) * weight[:, None, :]
            matrix = jt @ j
            rhs = (jt @ residual[..., None]).squeeze(-1)
            step = np.linalg.solve(
                matrix + np.diag(ridge), (rhs + ridge * (ref - z))[..., None]
            ).squeeze(-1)
            keep &= (
                np.isfinite(step).all(1)
                & (abs(step[:, 0]) < 1.4)
                & (abs(step[:, 3]) < 1.4)
            )
            z += np.where(keep[:, None], step, 0.0)
    a, b, c, e, g, h = z.T
    values = sample(
        right, x - a[:, None] - b[:, None] * U - c[:, None] * V, y + e[:, None]
    )
    final = target - g[:, None] * (values[..., 0] - center) - h[:, None]
    texture = np.mean(target**2, axis=1)
    keep &= (
        (abs(a - d) < 0.8)
        & (abs(e) < 0.75)
        & (abs(b) < 0.25)
        & (abs(c) < 0.25)
        & (g > 0.60)
        & (g < 1.5)
        & (a > 1.5)
        & (texture > 12)
        & (np.mean(final**2, axis=1) < 0.40 * texture)
        & (matrix[:, 0, 0] > 300)
        & (matrix[:, 3, 3] > 200)
    )
    return np.where(keep, a, d), np.where(keep, e, 0.0), keep
