"""Exposure-to-exposure horizontal motion with a gyro and a ground-plane prior.

Use the fixed nominal transform unless testing a temporary plane projection.
Both eyes are rectified before this function. There is no inference about motion inside the blind interval.
"""

from __future__ import annotations
from dataclasses import dataclass
import math

import cv2
import numpy as np

from ground_motion.plane import Assumption
from .. import profile

RES = 0.020
RADIUS = 16
WIDTH = 152
HEIGHT = 196
MIN_POINTS = 1250
MIN_CONTRAST = 1.4
EYES = 2


@dataclass(frozen=True)
class Exposure:
    pixels: np.ndarray  # before, after, with left and right in each
    rotations: np.ndarray  # horizontal at anchor from each body
    prior: np.ndarray  # horizontal translation in anchor coordinates
    blocks: int

    def check(self):
        shape = profile.load()[1].calibration.shape
        if (
            type(self.pixels) is not np.ndarray
            or self.pixels.shape != (2, 2, *shape)
            or self.pixels.dtype != np.uint8
            or type(self.blocks) is not int
            or not 2 <= self.blocks <= 13
        ):
            raise ValueError("invalid gap or stereo endpoints")
        for x, dims in ((self.prior, (2,)), (self.rotations, (2, 3, 3))):
            if (
                type(x) is not np.ndarray
                or x.shape != dims
                or x.dtype.kind != "f"
                or not np.isfinite(x).all()
            ):
                raise ValueError("invalid motion estimate")
        rotations = self.rotations
        if (
            np.linalg.norm(self.prior) > 2.6
            or np.any(rotations[:, 2, 2] < 0.55)
            or np.any(np.linalg.det(rotations) < 0.999999)
            or not np.allclose(
                rotations.transpose(0, 2, 1) @ rotations, np.eye(3), rtol=0, atol=1e-6
            )
        ):
            raise ValueError("rotation or translation outside range")


@dataclass(frozen=True)
class Raster:
    detail: np.ndarray
    valid: np.ndarray


def project(mount, rotation, displacement, corner, eye):
    """Metric grid column, row to the original rectified camera coordinates."""
    a = mount.body_from_optical
    cam = mount.calibration
    intrinsic = np.array(
        [[cam.f_px, 0.0, cam.cx_px], [0.0, cam.f_px, cam.cy_px], [0.0, 0.0, 1.0]]
    )
    q = rotation @ a[:3, :3]
    center = rotation @ a[:3, 3] + np.array([*displacement, Assumption().body_height])
    if eye == 1:
        center += cam.baseline_m * q[:, 0]
    grid = np.diag([RES, RES, 0.0])
    grid[:, 2] = [*corner, 0.0]
    grid[:, 2] -= center
    return intrinsic @ q.T @ grid


def raster(image, h, margin):
    roi = Assumption()
    shape = (WIDTH + 2 * margin, HEIGHT + 2 * margin)
    # Bandpass before warping so that the validity edge has no contrast.
    crop = image[roi.first_row : roi.stop_row].astype("f4")
    detail = crop - cv2.GaussianBlur(crop, (0, 0), 2.25)
    padded = np.zeros((*image.shape, 2), "f4")
    padded[roi.first_row : roi.stop_row, :, 0] = detail
    padded[roi.first_row : roi.stop_row, :, 1] = 1
    z = cv2.warpPerspective(
        padded, h, shape, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    )
    y, x = np.ogrid[: shape[1], : shape[0]]
    forward = x * h[2, 0] + y * h[2, 1] + h[2, 2] > 0.25
    mask = ((z[:, :, 1] > 0.999) & forward).astype("f4")
    return Raster(z[:, :, 0] * mask, mask)


def correlate(first, second):
    """Normalize only over the common actual support for each candidate."""

    def corr(a, b):
        return cv2.matchTemplate(a, b, cv2.TM_CCORR).astype(float)

    n = np.rint(corr(first.valid, second.valid))
    energy_a = corr(first.detail**2, second.valid)
    energy_b = corr(first.valid, second.detail**2)
    product = corr(first.detail, second.detail)
    contrast = np.sqrt(np.maximum(0, np.minimum(energy_a, energy_b)) / np.maximum(n, 1))
    strength = np.sqrt(np.maximum(0, energy_a) * np.maximum(0, energy_b))
    ok = (n >= MIN_POINTS) & (contrast >= MIN_CONTRAST)
    score = np.where(ok, np.clip(product / np.maximum(strength, 1e-6), -1, 1), -1)
    return score, n, contrast


def refine(scores, i, j):
    def offset(a, b, c):
        if min(a, c) <= -1 or a + c >= 2 * b:
            return 0.0
        return float(np.clip(0.5 * (a - c) / (a - 2 * b + c), -0.5, 0.5))

    x, y = float(j), float(i)
    if 0 < j < scores.shape[1] - 1:
        x += offset(*scores[i, j - 1 : j + 2])
    if 0 < i < scores.shape[0] - 1:
        y += offset(*scores[i - 1 : i + 2, j])
    return RES * (np.array([x, y]) - RADIUS)


@dataclass(frozen=True)
class Peak:
    shift: np.ndarray
    best: float
    margin: float
    center: float
    side: float
    support: float
    contrast: float
    edge: bool

    @property
    def valid(self):
        return self.best > 0.0


def peak(score, n, contrast):
    center = float(score[RADIUS, RADIUS])
    i, j = np.unravel_index(score.argmax(), score.shape)
    best = float(score[i, j])
    if best <= 0.0:
        return Peak(np.zeros(2), 0.0, 0.0, center, 0.0, 0.0, 0.0, False)
    y, x = np.ogrid[: score.shape[0], : score.shape[1]]
    r2 = (y - i) ** 2 + (x - j) ** 2
    margin = best - max(0.0, float(score[r2 >= 25].max()))
    side = best - max(0.0, float(score[r2 >= 4].max()))
    edge = bool(min(i, j, 2 * RADIUS - i, 2 * RADIUS - j) == 0)
    return Peak(
        refine(score, i, j),
        best,
        margin,
        center,
        side,
        float(n[i, j]),
        float(contrast[i, j]),
        edge,
    )


@dataclass(frozen=True)
class Registration:
    left: Peak
    right: Peak
    both: Peak

    @property
    def difference(self):
        return float(np.linalg.norm(self.left.shift - self.right.shift))

    @property
    def guarded(self):
        p = self.both
        return (
            p.best >= 0.35
            and p.margin >= 0.09
            and not p.edge
            and self.left.valid
            and self.right.valid
            and self.difference <= 0.035
        )


def grids(data, *, mount=None):
    data.check()
    mount = profile.load()[1] if mount is None else mount
    # Center a common search window halfway along the measured displacement.
    corner = np.array([0.72, -HEIGHT * RES / 2]) + data.prior * 0.5
    volume = []
    for eye in range(EYES):
        h0 = project(mount, data.rotations[0], np.zeros(2), corner - RES * RADIUS, eye)
        h1 = project(mount, data.rotations[1], data.prior, corner, eye)
        a = raster(data.pixels[0, eye], h0, RADIUS)
        b = raster(data.pixels[1, eye], h1, 0)
        volume.append((a, b))
    return volume


def conventional(grids):
    volume = [correlate(*g) for g in grids]
    left, right = volume
    score = (left[0] + right[0]) * 0.5
    n = np.minimum(left[1], right[1])
    contrast = np.minimum(left[2], right[2])
    return Registration(peak(*left), peak(*right), peak(score, n, contrast))


def match(data):
    return conventional(grids(data))


def relative(anchor, current):
    c, s = math.cos(anchor[2]), math.sin(anchor[2])
    return np.array([[c, s], [-s, c]]) @ (current[:2] - anchor[:2])
