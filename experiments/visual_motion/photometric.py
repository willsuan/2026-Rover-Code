"""Symmetric direct refinement using calibrated disparity and a gyro rotation."""

from __future__ import annotations
from dataclasses import dataclass

import cv2
import numpy as np
from stereo_odometry import motion as M

from .geometry import convert


@dataclass(frozen=True)
class Samples:
    """Subsampled rays in metres and brightness in grayscale digital numbers."""

    points: np.ndarray
    values: np.ndarray


def sample(pair, rows, step=3):
    cam = pair.image.camera
    y, x = np.mgrid[4:rows:step, 4 : cam.width - 4 : step]
    d = pair.stereo[y, x].astype(float) + cam.offset_px
    valid = (d > 2.2) & (d < cam.f_px * cam.baseline_m / 0.28)
    x, y = x[valid], y[valid]
    xyz = M.bearings(cam, np.column_stack((x, y))) * (
        cam.f_px * cam.baseline_m / d[valid, None]
    )
    return Samples(xyz, pair.image.left[y, x].astype(float))


def gradients(image):
    a = image.astype("f4")
    dx = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)
    dy = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
    return cv2.merge((a, dx, dy))


def term(cam, rows, rotated, values, target, t, gain, reverse):
    z = rotated + t
    xy = M.project(cam, z)
    ok = (
        (z[:, 2] > 0.25)
        & (xy[:, 0] >= 3)
        & (xy[:, 0] < cam.width - 3)
        & (xy[:, 1] >= 3)
        & (xy[:, 1] < rows)
    )
    if np.count_nonzero(ok) < 60:
        raise M.Lost("brightness_support")
    p = xy[ok]
    gray, gx, gy = (
        cv2.remap(target, p.astype("f4")[:, None, :], None, cv2.INTER_LINEAR)[:, 0]
        .astype(float)
        .T
    )
    inv = 1.0 / z[ok, 2]
    grad = (
        np.column_stack(
            [
                cam.f_px * gx,
                cam.f_px * gy,
                -gx * (p[:, 0] - cam.cx_px) - gy * (p[:, 1] - cam.cy_px),
            ]
        )
        * inv[:, None]
    )
    if not reverse:
        error = gray - gain * values[ok]
        jac = np.column_stack((grad, -values[ok]))
    else:
        error = values[ok] - gain * gray
        jac = np.column_stack((-gain * grad, -gray))
    return error, jac


def align(mount, prior, current, start, steps=5):
    rows = mount.usable_rows
    cam = mount.calibration
    r = start[:3, :3]
    estimate = start[:3, 3].copy()
    a = sample(prior, rows)
    b = sample(current, rows)
    if (
        len(a.values) < 80
        or len(b.values) < 80
        or min(a.values.std(), b.values.std()) < 4.0
    ):
        raise M.Lost("brightness_variation")
    first = gradients(prior.image.left)
    second = gradients(current.image.left)
    u = a.points @ r.T
    v = b.points @ r
    gain = np.clip(b.values.mean() / max(5.0, a.values.mean()), 0.6, 1.6)
    for k in range(steps):
        e1, j1 = term(cam, rows, u, a.values, second, estimate, gain, False)
        e2, j2 = term(cam, rows, v, b.values, first, -r.T @ estimate, gain, True)
        j2[:, :3] = -j2[:, :3] @ r.T
        e = np.concatenate((e1, e2))
        J = np.vstack((j1, j2))
        delta = max(5.0, 14.0 * (0.60**k))
        w = 1.0 / (1.0 + (e / delta) ** 2)
        h = J.T * w
        system = h @ J
        if np.linalg.cond(system) > 1.0e6:
            raise M.Lost("brightness_conditioning")
        shift = np.linalg.solve(system, -h @ e)
        estimate += shift[:3]
        gain += shift[3]
        if np.linalg.norm(estimate - start[:3, 3]) > 0.045 or not 0.5 < gain < 2.0:
            raise M.Lost("brightness_shift")
    return M.transform(r, estimate), float(gain), float(np.median(abs(e)))


def refine(mount, tracks, imu, prior, current, step):
    pose, gain, residual = align(mount, prior, current, step.camera_motion)
    opt = M.screen(mount.calibration, tracks, pose, "direct")
    return convert(mount, opt, imu), gain, residual
