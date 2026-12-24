"""Stationary stereo consistency on the nominal, surveyed horizontal fixture.

Does not infer the camera mount or change the odometer. Even perfect plane
agreement cannot witness arbitrary rigid transformations of the rig.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import cv2
import numpy as np
from stereo_quality.data import Images
from visual_motion import profile, imu, geometry
from .plane import Assumption


METHODS = ("sgbm", "direct", "tiled")
ROWS = slice(22, 78)
COLS = slice(18, 174)


class Insufficient(ValueError):
    """Neither evidence of a moved rig nor a reason to accept it."""


@dataclass(frozen=True)
class Result:
    plane: tuple[float, float, float] | None
    expected: tuple[float, float, float]
    horizontal_px: float | None
    vertical_px: float | None
    score_px: float | None
    reason: str

    def classify(self, threshold):
        if (
            type(threshold) not in (int, float)
            or not math.isfinite(threshold)
            or threshold <= 0
        ):
            raise ValueError("invalid discrepancy limit")
        if self.score_px is None:
            return "unknown"
        return "warning" if self.score_px > threshold else "consistent"


@lru_cache(maxsize=1)
def grid():
    cam = profile.load()[1].calibration
    if cam.shape != (120, 192) or cam.offset_px != 0.0:
        raise ValueError("unsupported fixture")
    v, u = np.mgrid[ROWS, COLS]
    u, v = u.ravel().astype(float), v.ravel().astype(float)
    idx = ((v - ROWS.start) // 8 * 13 + (u - COLS.start) // 12).astype(np.int32)
    rays = np.column_stack(
        ((u - cam.cx_px) / cam.f_px, (v - cam.cy_px) / cam.f_px, np.ones(len(u)))
    )
    for a in (u, v, rays, idx):
        a.flags.writeable = False
    return u, v, rays, idx


def nominal(up):
    mount = profile.load()[1]
    c = mount.calibration
    a = mount.body_from_optical
    z = imu.level(up)[2]
    depth = Assumption().body_height + z @ a[:3, 3]
    return -(a[:3, :3].T @ z) * (c.f_px * c.baseline_m / depth)


def rms(delta):
    if delta.shape != (3,) or not np.isfinite(delta).all():
        raise ValueError("invalid disparity plane")
    return float(np.sqrt(np.mean(np.square(grid()[2] @ delta))))


def channels(image, sigma):
    a = cv2.GaussianBlur(image.astype("f4") - 128.0, (5, 5), sigma)
    return cv2.merge(
        [
            a,
            cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3, scale=0.125),
            cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3, scale=0.125),
        ]
    )


def sample(a, u, v):
    if (
        u.min() < 2
        or v.min() < 2
        or u.max() > a.shape[1] - 3
        or v.max() > a.shape[0] - 3
    ):
        raise Insufficient("excessive warp")
    xy = np.column_stack((u, v)).astype("f4")
    return cv2.remap(a, xy[:, None], None, cv2.INTER_LINEAR)[:, 0].T.astype(float)


def warp(q):
    """Solve the left disparity at the midpoint exactly, with its derivatives."""
    _, _, rays, _ = grid()
    f = profile.load()[1].calibration.f_px
    # u_left = u + d/2 and v_left = v - vertical/2.
    denom = 1 - 0.5 * q[0] / f
    if not 0.8 < denom < 1.2:
        raise Insufficient("excessive tilt")
    d = (rays @ q[:3] - 0.5 * q[3] * q[1] / f) / denom
    left_rays = rays.copy()
    left_rays[:, 0] += 0.5 * d / f
    left_rays[:, 1] -= 0.5 * q[3] / f
    return d, left_rays / denom, -0.5 * q[1] / (denom * f)


def jacobian(a, b, q):
    u, v, _, _ = grid()
    d, A, extra = warp(q)
    shift, gain, bias = q[3:]
    value, lx, ly = sample(a, u + 0.5 * d, v - 0.5 * shift)
    r, rx, ry = sample(b, u - 0.5 * d, v + 0.5 * shift)
    residual = value - gain * r - bias
    g = 0.5 * (lx + gain * rx)
    z = np.column_stack(
        (A * g[:, None], -0.5 * (ly + gain * ry) + extra * g, -r, -np.ones(len(g)))
    )
    return residual, z, value


def reweight(w, diff, g, scale):
    # Reject the motion of a small obstacle even where it has strong texture.
    idx = grid()[3]
    numerator = np.bincount(idx, w * diff * g)
    den = np.bincount(idx, w * g * g) + 1e-4
    delta = numerator / den
    disagreement = np.square(delta - np.median(delta)) / (0.07**2 + scale**2 / den)
    return w / (1 + disagreement[idx])


def direct(image, start, tiled):
    q = np.r_[start, 0.0, 1.0, 0.0]
    for sigma, scale, steps in ((1.4, 7.0, 4), (0.7, 3.0, 5)):
        a = channels(image.left, sigma)
        b = channels(image.right, sigma)
        for j in range(steps):
            diff, J, left = jacobian(a, b, q)
            w = 1 / (1 + (diff / scale) ** 2)
            if tiled and (j >= 2 or sigma < 1.0):
                w = reweight(w, diff, J[:, 2], scale)
            lhs = (J.T * w) @ J
            step = -np.linalg.solve(lhs + np.eye(6) * 1e-5, J.T @ (w * diff))
            q += 0.85 * step
            if (
                not np.isfinite(q).all()
                or abs(q[3]) > 2.5
                or not 0.45 < q[4] < 1.8
                or abs(q[5]) > 45
            ):
                raise Insufficient("brightness or alignment")
    texture = np.linalg.eigvalsh(J[:, 2:4].T @ J[:, 2:4] / len(diff))
    if min(texture) < 1.15**2 or np.std(left) < 7.0:
        raise Insufficient("weak texture")
    if np.median(abs(diff)) > 0.19 * np.std(left) or w.mean() < 0.22:
        raise Insufficient("poor correspondence")
    return q[:3], float(q[3])


def sgbm(image, start):
    arr = geometry.Matcher(profile.load()[1]).prepare(image).stereo[ROWS, COLS].ravel()
    use = (arr > 0) & (arr < 32)
    if use.mean() < 0.55:
        raise Insufficient("few stereo matches")
    y = arr[use].astype(float)
    x = grid()[2][use]
    q = start.copy()
    for s in (1.0, 0.7, 0.45, 0.35, 0.35):
        r = x @ q - y
        w = 1 / (1 + np.square(r / s))
        if w.mean() < 0.25:
            raise Insufficient("poor stereo agreement")
        gram = (x.T * w) @ x
        if np.linalg.cond(gram) > 1.0e4:
            raise Insufficient("weak stereo support")
        q = np.linalg.solve(gram, x.T @ (w * y))
    return q, None


def observe(image, up, method="tiled"):
    if (
        method not in METHODS
        or type(image) is not Images
        or image.camera != profile.load()[1].calibration
    ):
        raise ValueError("invalid camera profile or method")
    start = nominal(up)
    if (grid()[2] @ start).min() < 1.0:
        raise ValueError("insufficient floor in nominal crop")
    known = tuple(map(float, start))
    try:
        if method == "sgbm":
            plane, vertical = sgbm(image, start)
        else:
            plane, vertical = direct(image, start, method == "tiled")
        if not np.isfinite(plane).all() or (grid()[2] @ plane).min() < 0.5:
            raise Insufficient("plane geometry")
        horizontal = rms(plane - start)
        return Result(
            tuple(map(float, plane)),
            known,
            horizontal,
            vertical,
            math.hypot(horizontal, vertical or 0.0),
            "",
        )
    except Insufficient as e:
        return Result(None, known, None, None, None, str(e))
