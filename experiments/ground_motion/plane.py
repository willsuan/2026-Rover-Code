"""Metric horizontal displacement from a calibrated single camera and body rotation.

The model assumes locally horizontal, stationary ground at a known height
below the body reference. It never sees depth, wheel or motor requests.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from visual_motion import imu
from visual_motion.geometry import Mount


class Lost(ValueError):
    """Do not report an unconstrained visual estimate."""


@dataclass(frozen=True)
class Assumption:
    body_height: float = 0.414
    stop_row: int = 80
    first_row: int = 24
    stride: int = 4

    def __post_init__(self):
        if (
            not 0.15 < self.body_height < 1.0
            or type(self.stop_row) is not int
            or type(self.first_row) is not int
            or not 2 <= self.first_row < self.stop_row - 15
            or type(self.stride) is not int
            or not 2 <= self.stride <= 8
        ):
            raise ValueError("camera sampling assumption")


@dataclass(frozen=True)
class Image:
    pixels: np.ndarray
    differential: np.ndarray


@dataclass(frozen=True)
class Frame:
    points: np.ndarray
    intensity: np.ndarray
    gradient: np.ndarray


@dataclass(frozen=True)
class Result:
    velocity: np.ndarray
    shift: np.ndarray
    seed: np.ndarray
    gain: float
    residual: float
    zero_residual: float
    ambiguity: float
    conditioning: float
    count: int


@lru_cache(maxsize=1)
def grid():
    x, y, z = np.meshgrid(
        np.arange(-6, 7) * 0.02,
        np.arange(-1, 2) * 0.014,
        np.arange(-1, 2) * 0.014,
        indexing="ij",
    )
    xyz = np.column_stack([v.ravel() for v in (x, y, z)])
    xyz.flags.writeable = False
    return xyz


def image(photo, calibration):
    if (
        type(photo) is not np.ndarray
        or photo.shape != calibration.shape
        or photo.dtype != np.uint8
    ):
        raise ValueError("invalid grayscale exposure")
    a = photo.astype("f4")
    dx = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)
    dy = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
    return Image(a, cv2.merge([a, dx, dy]))


class Geometry:
    def __init__(self, mount: Mount, assumption=Assumption()):
        self.config = assumption
        self.cam = mount.calibration
        if assumption.stop_row > self.cam.height - 2:
            raise ValueError("incomplete ground projection")
        self.body = mount.body_from_optical[:3, :3].copy()
        self.offset = mount.body_from_optical[:3, 3].copy()
        c = self.cam
        y, x = np.mgrid[
            assumption.first_row : assumption.stop_row : assumption.stride,
            6 : c.width - 6 : assumption.stride,
        ]
        self.p = (y.ravel(), x.ravel())
        self.rays = np.column_stack(
            (
                (x.ravel() - c.cx_px) / c.f_px,
                (y.ravel() - c.cy_px) / c.f_px,
                np.ones(x.size),
            )
        )

    def project(self, source, target, rotation, up):
        normal = self.body.T @ up
        depth = -(self.rays @ normal)
        height = self.config.body_height + up @ self.offset
        if height < 0.25:
            raise Lost("ground elevation")
        use = depth > height / 5.0
        if np.count_nonzero(use) < 120:
            raise Lost("ground coverage")
        values = source.pixels[self.p][use].astype(float)
        if values.std() < 4:
            raise Lost("low contrast")
        xyz = self.rays[use] * (height / depth[use, None])
        xyz = xyz @ (self.body.T @ rotation @ self.body).T
        xyz += self.body.T @ (rotation @ self.offset - self.offset)
        return Frame(xyz, values, target.differential)

    def search(self, a, J, gain, guide=None):
        # Multiple full-period hypotheses, including an exactly stationary body.
        # A fixed subgrid bounds work independently of available features.
        offsets = grid()
        if guide is not None:
            if guide.shape != (3,) or not np.isfinite(guide).all():
                raise ValueError("invalid motion guide")
            offsets = np.vstack([offsets, guide])
        dx, dy, dz = (offsets @ J.T).T
        x, y, z = a.points[::3].T
        z = z[None] + dz[:, None]
        c = self.cam
        factor = c.f_px / np.maximum(z, 0.2)
        u = (x[None] + dx[:, None]) * factor + c.cx_px
        v = (y[None] + dy[:, None]) * factor + c.cy_px
        bad = (
            (u < 3)
            | (u >= c.width - 3)
            | (v < 3)
            | (v >= self.config.stop_row + 1)
            | (z < 0.25)
        )
        warped = cv2.remap(
            a.gradient[:, :, 0], u.astype("f4"), v.astype("f4"), cv2.INTER_LINEAR
        )
        residual = warped - gain * a.intensity[None, ::3]
        cost = 1 - 1 / (1 + (residual / 12) ** 2)
        cost[bad] = 0.65
        scores = cost.mean(1)
        zero = scores[len(grid()) // 2]
        if guide is not None:
            norm = ((offsets - guide) / [0.034, 0.016, 0.016]) ** 2
            scores += 0.10 * (1.0 - np.exp(-norm.sum(axis=1) * 0.5))
        best = int(np.argmin(scores))
        far = np.linalg.norm(offsets - offsets[best], axis=-1) > 0.046
        return offsets[best], float(zero), float(scores[far].min() - scores[best])

    def residuals(self, frame, matrix, dx, gain, reverse):
        c = self.cam
        x, y, z = (frame.points + matrix @ dx).T
        scale = c.f_px / np.maximum(0.25, z)
        a, b = x * scale, y * scale
        u, v = a + c.cx_px, b + c.cy_px
        use = (
            (u >= 3)
            & (u < c.width - 3)
            & (v >= 3)
            & (v < self.config.stop_row + 1)
            & (z > 0.25)
        )
        if np.count_nonzero(use) < 100:
            raise Lost("ground support")
        coords = np.column_stack((u[use], v[use])).astype("f4")
        grey, gx, gy = (
            cv2.remap(frame.gradient, coords[:, None], None, cv2.INTER_LINEAR)[:, 0]
            .astype(float)
            .T
        )
        grad = (
            np.column_stack((gx * c.f_px, gy * c.f_px, -gx * a[use] - gy * b[use]))
            / z[use, None]
        )
        fixed = frame.intensity[use]
        if reverse:
            return fixed - gain * grey, np.column_stack(
                (-gain * (grad @ matrix), -grey)
            )
        return grey - gain * fixed, np.column_stack((grad @ matrix, -fixed))

    def align(
        self, prior, current, rotation: imu.Interval, *, seed=None, steps=5, guide=None
    ):
        if type(steps) is not int or not 1 <= steps <= 12:
            raise ValueError("registration iterations")
        B = rotation.previous_from_current
        H = rotation.horizontal_from_previous
        J0 = -self.body.T @ B.T @ H.T
        J1 = self.body.T @ H.T
        a = self.project(prior, current, B.T, H[2])
        b = self.project(current, prior, B, H[2] @ B)
        gain = float(
            np.clip(b.intensity.mean() / max(1.0, a.intensity.mean()), 0.60, 1.70)
        )
        if seed is None:
            seed, zero, margin = self.search(a, J0, gain, guide)
        else:
            if seed.shape != (3,) or not np.isfinite(seed).all():
                raise ValueError("registration seed")
            zero = margin = 0.0
        dx = seed.astype(float)
        for j in range(steps):
            e, g = self.residuals(a, J0, dx, gain, False)
            e1, g1 = self.residuals(b, J1, dx, gain, True)
            diff = np.concatenate((e, e1))
            jac = np.row_stack((g, g1))
            sigma = max(4.0, 13 * (0.65**j))
            weight = 1 / (1 + (diff / sigma) ** 2)
            w = jac.T * weight
            gram = w @ jac
            condition = np.linalg.cond(gram)
            if condition > 1e6:
                raise Lost("ill conditioned alignment")
            rhs = -w @ diff
            if guide is not None:
                # Soft continuity in the weakly observed vertical direction.
                prior = np.asarray([0.15, 0.35, 2.0]) * 1e6
                gram[np.diag_indices(4)] += np.r_[prior, 0.0]
                rhs[:3] += prior * (guide - dx)
            delta = np.linalg.solve(gram, rhs)
            dx += delta[:3]
            gain += delta[3]
            if (
                np.linalg.norm(dx) > 0.17
                or not 0.5 < gain < 2.0
                or not np.isfinite(dx).all()
            ):
                raise Lost("alignment bounds")
        c, s = np.cos(rotation.angle / 2), np.sin(rotation.angle / 2)
        velocity = np.array([c * dx[0] + s * dx[1], -s * dx[0] + c * dx[1]]) / 0.1
        return Result(
            velocity,
            dx,
            seed,
            gain,
            float(np.median(abs(diff))),
            zero,
            margin,
            float(condition),
            len(diff),
        )
