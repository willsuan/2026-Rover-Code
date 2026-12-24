"""Local direct refinement of an already accepted stereo pose.

No GPS or tilt input. Rejected updates preserve the original increment.
Photometric predictions stay frozen at the original camera movement.
"""

from __future__ import annotations
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from stereo_odometry.motion import apply, bearings, invert, transform
from .conditions import rigid
from .render import projectable


@dataclass(frozen=True)
class Step:
    query_from_source: np.ndarray
    reason: str
    points: int
    iterations: int
    reduction: float


def design(s, q, model):
    if model is None:
        # Fixed geometry and source brightness. The optimizer estimates a
        # separate affine transfer to account for camera exposure changes.
        delta, gray = 0.0, s.intensity
        scale = np.full(len(s), 6.0, dtype=float)
    else:
        e = model.forecast(s, q)
        delta, gray, scale = e.delta, e.mean, e.scale
    p = s.camera
    z = p.axial(s.d + delta)
    xyz = bearings(p, s.xy) * z[:, None]
    return xyz, gray.astype(float), np.clip(scale, 2.5, 16).astype(float)


def bilinear(image, uv):
    """Value and derivative on the same interpolation cell."""
    i = uv.astype(np.int32)
    x, y = i.T
    u, v = (uv - i).T
    a = image[y, x].astype(float)
    b = image[y, x + 1].astype(float)
    c = image[y + 1, x].astype(float)
    d = image[y + 1, x + 1].astype(float)
    dx, dy = b - a, c - a
    xy = d - c - dx
    return a + u * dx + v * dy + u * v * xy, dx + v * xy, dy + u * xy


def derivatives(cam, target, points):
    """Derivative for a left perturbation, translation then rotation."""
    if not np.isfinite(points).all() or np.any(points[:, 2] <= 0.16):
        raise ValueError("nonpositive range")
    inv = 1.0 / points[:, 2]
    ray = points[:, :2] * inv[:, None]
    uv = cam.f_px * ray + [cam.cx_px, cam.cy_px]
    if np.any(uv < 0) or np.any(uv >= [cam.width - 1, cam.height - 1]):
        raise ValueError("projection boundary")
    gray, x, y = bilinear(target, uv)
    slope = (
        np.column_stack((x, y, -x * ray[:, 0] - y * ray[:, 1]))
        * (cam.f_px * inv)[:, None]
    )
    return gray, np.column_stack((slope, np.cross(points, slope)))


def residual(cam, image, points, expected, light):
    value, jac = derivatives(cam, image, points)
    # Bias at middle gray and relative gain have similar numerical scales.
    gain = (expected - 128.0) / 64
    e = value - expected - gain * light[0] - light[1]
    return e, np.column_stack((jac, -gain, -np.ones(len(gain))))


def update(m, delta):
    return transform(cv.Rodrigues(delta[3:6])[0], delta[:3]) @ m


def enough(s):
    if len(s) < 120:
        return False
    xy = s.xy.astype(int)
    block = 4 * (3 * xy[:, 1] // s.camera.height) + (4 * xy[:, 0] // s.camera.width)
    return np.count_nonzero(np.bincount(block, minlength=12) >= 8) >= 5


def supported(s, xyz, pose, e, jac, mean):
    """Verify texture in the observed image and independent spatial coverage.

    Exposure terms alone can lower residuals even on a completely flat
    target. Require actual image gradients and correlation after adjustment.
    """
    scale = apply(pose, xyz)[:, 2] / s.camera.f_px
    gradient = np.linalg.norm(jac[:, :3], axis=1) * scale
    textured = gradient >= 4.0
    agrees = abs(e) <= 12.0
    if (
        textured.mean() < 0.35
        or agrees.mean() < 0.55
        or not enough(s.subset(agrees & textured))
    ):
        return False
    # Include outliers but limit leverage of extreme brightness changes.
    y = mean + np.clip(e, -40.0, 40.0)
    x = mean - mean.mean()
    y = y - y.mean()
    den = np.linalg.norm(x) * np.linalg.norm(y)
    return den > 0 and (x @ y) / den >= 0.65


def align(surface, initial, target, model=None, *, rounds=6):
    """Try a robust brightness and camera correction with bounded innovation."""
    origin = rigid(initial)
    cam = surface.camera
    if (
        target.shape != cam.shape
        or target.dtype != np.uint8
        or type(rounds) is not int
        or not 1 <= rounds <= 16
    ):
        raise ValueError("alignment input")
    s, q = projectable(surface, origin)
    valid = np.all((q.uv > 6) & (q.uv < [cam.width - 7, cam.height - 7]), axis=1)
    valid &= (
        (s.features[:, 4] > 5) & (s.features[:, 13] > 0.6) & (s.features[:, 11] > 0.75)
    )
    s, q = s.subset(valid), q.subset(valid)

    def decline(reason, count=0):
        return Step(origin, reason, len(s), count, 0.0)

    if not enough(s):
        return decline("support")
    xyz, mean, scale = design(s, q, model)
    current = origin
    light = np.zeros(2)
    # All arms use the same robustifier, regularization and trust limits.
    precision = np.array([0.02] * 3 + [0.01] * 3 + [10.0, 15.0]) ** -2
    try:
        e, j = residual(cam, target, apply(origin, xyz), mean, light)
    except ValueError:
        return decline("range")

    def loss(r, a):
        return (
            np.log1p((r / (2 * scale)) ** 2).sum()
            + ((a**2) * precision[6:]).sum() * 0.25
        )

    first = last = loss(e, light)
    count = 0
    for it in range(rounds):
        w = 1.0 / ((2 * scale) ** 2 + e**2)
        lhs = j.T @ (w[:, None] * j) + np.diag(precision * 0.25)
        rhs = -j.T @ (w * e)
        rhs[6:] -= precision[6:] * light * 0.25
        if not np.isfinite(lhs).all() or np.linalg.cond(lhs) > 1e11:
            return decline("condition", count)
        try:
            step = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            return decline("solve", count)
        if not np.isfinite(step).all():
            return decline("nonfinite", count)
        accepted = False
        for multiplier in (1.0, 0.5, 0.25):
            proposed = update(current, multiplier * step)
            change = proposed @ invert(origin)
            trial = light + multiplier * step[6:]
            if (
                np.linalg.norm(change[:3, 3]) > 0.035
                or np.trace(change[:3, :3]) < 1 + 2 * np.cos(0.025)
                or np.any(abs(trial) > [20, 35])
            ):
                continue
            try:
                err, jac = residual(
                    cam, target, apply(rigid(proposed), xyz), mean, trial
                )
            except ValueError:
                continue
            cost = loss(err, trial)
            if np.isfinite(cost) and cost < last - 1e-8:
                current, light, last, e, j = proposed, trial, cost, err, jac
                count += 1
                accepted = True
                break
        if not accepted or np.linalg.norm(step[:6]) < 1e-6:
            break
    if not count:
        return decline("no_descent")
    if not supported(s, xyz, current, e, j, mean):
        return decline("agreement", count)
    return Step(current, "refined", len(s), count, float(1 - last / first))
