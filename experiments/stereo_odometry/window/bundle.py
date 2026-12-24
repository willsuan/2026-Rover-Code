"""Robust stereo bundle adjustment with three parameters per scene point."""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np
from .. import motion as M
from . import landmarks as L


@dataclass(frozen=True)
class Solution:
    camera_from_first: np.ndarray
    scene: np.ndarray
    iterations: int
    support: int
    long: int
    median_before: float
    median_after: float


def linearize(cam, poses, points, obs):
    """Left camera perturbation [translation, rotation]. Points live in camera 0."""
    r = poses[obs.camera, :3, :3]
    v = poses[obs.camera, :3, 3]
    xyz = (r @ points[obs.point, :, None]).squeeze(-1) + v
    z = xyz[:, 2]
    if (z <= 0.15).any() or not np.isfinite(xyz).all():
        raise M.Lost("invalid_landmark")
    s = cam.f_px / z
    predicted = np.column_stack((xyz[:, 0] * s, xyz[:, 1] * s, cam.baseline_m * s))
    a = np.zeros((len(z), 3, 3))
    a[:, 0, 0] = a[:, 1, 1] = s
    a[:, :, 2] = -predicted / z[:, None]
    cam_j = np.concatenate((a, np.cross(xyz[:, None, :], a)), axis=2)
    point_j = a @ r
    predicted += np.array([cam.cx_px, cam.cy_px, -cam.offset_px])
    return predicted, cam_j, point_j


def residual(obs, expected, width, ratio=1.0):
    error = obs.measurements - expected
    stereo = np.isfinite(obs.measurements[:, 2])
    error[~stereo, 2] = 0.0
    xy = np.sum(error[:, :2] ** 2, axis=1)
    pixels = 1 / (1 + xy / (width * width))
    depth = ratio * stereo / (1 + (error[:, 2] / max(0.45, 0.7 * width)) ** 2)
    return error, np.column_stack((pixels, pixels, depth))


def reduce(obs, cam_j, point_j, error, weight):
    """One small dense camera solve after eliminating independent 3D landmarks."""
    count = len(obs.points)
    n = len(obs.poses) - 1
    right = weight * error
    jtw = point_j.transpose(0, 2, 1) * weight[:, None, :]
    a = np.zeros((6 * n, 6 * n))
    b = np.zeros((count, 3, 3))
    c = np.zeros((count, 3, n, 6))
    u = np.zeros(6 * n)
    v = np.zeros((count, 3))
    np.add.at(b, obs.point, jtw @ point_j)
    np.add.at(v, obs.point, (jtw @ error[:, :, None]).squeeze(2))
    for k in range(n):
        keep = obs.camera == k + 1
        idx = slice(6 * k, 6 * k + 6)
        j = cam_j[keep].reshape(-1, 6)
        w = weight[keep].ravel()
        a[idx, idx] = j.T @ (j * w[:, None])
        u[idx] = j.T @ right[keep].ravel()
        c[obs.point[keep], :, k, :] = jtw[keep] @ cam_j[keep]
    cross = c.reshape(count, 3, 6 * n)
    try:
        inverse = np.linalg.inv(b + np.eye(3) * 1.0e-9)
    except np.linalg.LinAlgError as reason:
        raise M.Lost("singular_landmark") from reason
    projection = (inverse @ cross).reshape(-1, n * 6).T
    h = a - projection @ cross.reshape(-1, n * 6)
    rhs = u - projection @ v.ravel()
    if (
        not np.isfinite(h).all()
        or not np.isfinite(rhs).all()
        or np.any(h.diagonal() <= 0)
        or np.linalg.cond(h) > 1.0e11
    ):
        raise M.Lost("singular_camera")
    try:
        delta = np.linalg.solve(h + np.eye(n * 6) * 1.0e-8, rhs)
    except np.linalg.LinAlgError as reason:
        raise M.Lost("singular_camera") from reason
    local = v - (cross @ delta)
    dp = (inverse @ local[:, :, None]).squeeze(2)
    if not np.isfinite(delta).all() or not np.isfinite(dp).all():
        raise M.Lost("nonfinite_step")
    return delta.reshape(n, 6), dp


def update(poses, delta):
    after = poses.copy()
    for k, q in enumerate(delta, 1):
        if np.linalg.norm(q[:3]) > 0.15 or np.linalg.norm(q[3:]) > 0.05:
            raise M.Lost("large_window_step")
        after[k] = M.transform(cv2.Rodrigues(q[3:])[0], q[:3]) @ poses[k]
    return after


def solve(cam, pairs, *, ratio=1.0, iterations=6):
    return fit(cam, pairs, L.build(cam, pairs), ratio, iterations)


def fit(cam, pairs, obs, ratio, iterations):
    if not 1 <= iterations <= 8 or not 0.1 <= ratio <= 10:
        raise ValueError("invalid solver configuration")
    y = obs.poses.copy()
    p = obs.points.copy()
    for i, width in enumerate(
        (2.0, 1.1, 0.75, 0.55, 0.5, 0.5, 0.5, 0.5)[:iterations], 1
    ):
        expected, j, g = linearize(cam, y, p, obs)
        e, weight = residual(obs, expected, width, ratio)
        if i == 1:
            before = float(np.median(np.linalg.norm(e[:, :2], axis=1)))
        step, point_step = reduce(obs, j, g, e, weight)
        y = update(y, step)
        length = np.linalg.norm(point_step, axis=1)
        limit = 0.25 * np.linalg.norm(p, axis=1)
        p += point_step * np.minimum(1.0, limit / np.maximum(length, 1.0e-12))[:, None]
        if width <= 0.5 and np.max(abs(step)) < 1.0e-7:
            break
    expected = linearize(cam, y, p, obs)[0]
    after = float(
        np.median(np.linalg.norm((expected - obs.measurements)[:, :2], axis=1))
    )
    if not np.isfinite(after) or after > max(before + 0.05, 0.7):
        raise M.Lost("window_residual")
    # Re-check every refined relative transform through the old stereo tests.
    for k, pair in enumerate(pairs):
        M.screen(cam, pair.tracks, y[k + 1] @ M.invert(y[k]), "window")
    return Solution(y, p, i, len(p), int(np.sum(obs.counts() >= 3)), before, after)
