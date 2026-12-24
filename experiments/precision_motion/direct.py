"""Bidirectional metric refinement around a coarse translation from two images.

The gyro fixes the relative attitude. Translation and relative exposure remain
free. Use one shared 3-D increment and gain for both cameras and directions.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np

from ground_motion import native, plane
from visual_motion import profile

FEATURES = (
    "change_forward",
    "change_left",
    "vertical",
    "gain",
    "median_error",
    "step_m",
    "steps",
    "fraction",
    "condition_log",
    "minor",
    "major",
    "edge_x",
    "edge_y",
    "weighted_fraction",
    "before",
    "recentered",
)


@dataclass(frozen=True)
class Fit:
    displacement: np.ndarray
    evidence: np.ndarray


def images(pixels):
    return tuple(plane.image(frame, profile.load()[1].calibration) for frame in pixels)


def constraints(geo, first, second, rotations, seed):
    """Rebase around the seed so interpolation sees only a small correction."""
    before, current = rotations
    relative = before.T @ current
    j0 = -geo.body.T @ current.T
    j1 = geo.body.T @ before.T
    old, new = first, second
    a = geo.project(old, new, relative.T, before[2])
    b = geo.project(new, old, relative, current[2])

    def center(f, j):
        return replace(f, points=np.ascontiguousarray(f.points + j @ seed))

    return ((center(a, j0), j0, False), (center(b, j1), j1, True))


def direction(normal):
    # Marginalize heave and exposure before reporting directional conditioning.
    cross = normal[:2, 2:]
    metric = normal[:2, :2] - cross @ np.linalg.solve(normal[2:, 2:], cross.T)
    a, b, c = metric[0, 0], metric[0, 1], metric[1, 1]
    distance = np.hypot(a - c, 2 * b)
    low, high = (a + c - distance) * 0.5, (a + c + distance) * 0.5
    if low <= 0:
        raise plane.Lost("unobservable direction")
    return (np.log(low), np.log(high), (a - c) / (a + c), 2 * b / (a + c))


def align(
    first, second, rotations, guide, mount, *, recentered=False, fast=True, iterations=4
):
    if (
        type(iterations) is not int
        or not 1 <= iterations <= 8
        or type(fast) is not bool
        or type(rotations) is not np.ndarray
        or rotations.shape != (2, 3, 3)
        or not np.isfinite(rotations).all()
        or np.any(np.linalg.det(rotations) < 0.999999)
        or not np.allclose(
            rotations.transpose(0, 2, 1) @ rotations, np.eye(3), rtol=0.0, atol=1e-6
        )
        or len(first) != 2
        or len(second) != 2
        or guide.shape != (2,)
        or not np.isfinite(guide).all()
        or np.linalg.norm(guide) > 2.6
    ):
        raise ValueError("invalid stereo seed")
    seed = np.array([*guide, 0.0])
    geometry = native.Native if fast else plane.Geometry
    terms = []
    geo = geometry(mount)
    for eye in range(2):
        # The second camera is displaced along the first camera's x axis.
        if eye:
            geo.offset += geo.cam.baseline_m * geo.body[:, 0]
        terms.extend(constraints(geo, first[eye], second[eye], rotations, seed))
    total = sum(len(f.intensity) for f, _, _ in terms)
    bright = [f.intensity.mean() for f, _, _ in terms]
    gain = float(
        np.clip((bright[1] + bright[3]) / max(2.0, bright[0] + bright[2]), 0.60, 1.70)
    )
    estimate = np.zeros(3)
    for i in range(iterations):
        rows = [geo.residuals(f, j, estimate, gain, rev) for f, j, rev in terms]
        residual = np.concatenate([x for x, _ in rows])
        jac = np.concatenate([v for _, v in rows])
        if i == 0:
            initial = float(np.median(np.abs(residual)))
        weight = 1.0 / (1.0 + np.square(residual / max(4.0, 12.0 * 0.60**i)))
        left = jac.T * weight
        normal = left @ jac
        condition = np.linalg.cond(normal)
        if not condition < 1.0e6:
            raise plane.Lost("unobservable stereo motion")
        change = np.linalg.solve(normal, -(left @ residual))
        estimate += change[:3]
        gain += change[3]
        if not np.linalg.norm(estimate) < 0.060 or not 0.50 < gain < 2.0:
            raise plane.Lost("refinement outside neighborhood")
        step = np.linalg.norm(change[:3])
        if i >= 1 and step < 0.00003 and abs(change[3]) < 0.0002:
            break
    evidence = np.array(
        [
            *estimate,
            gain,
            np.median(np.abs(residual)),
            step,
            i + 1,
            len(residual) / total,
            np.log(condition),
            *direction(normal),
            weight.mean(),
            initial,
            float(recentered),
        ]
    )
    if evidence.shape != (len(FEATURES),) or not np.isfinite(evidence).all():
        raise ValueError("invalid photometric result")
    return Fit(guide + estimate[:2], evidence)
