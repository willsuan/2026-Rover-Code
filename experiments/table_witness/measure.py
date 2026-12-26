"""Estimate a planar table discrepancy from auxiliary grayscale images only."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import atan2, cos, hypot, isfinite, radians, sin, sqrt

import cv2 as cv
import numpy as np

from grip_depth.pair_review import geometry
from rover_replay.records import canonical, digest

SIZE = 640
SIDE_MM = 36.0
DISK_MM = 250.0
PLATE = tuple(range(40, 48))
WITNESS = (48, 49)
SURVEY = {
    40: (-165, -165),
    41: (0, -185),
    42: (165, -165),
    43: (185, 0),
    44: (165, 165),
    45: (0, 185),
    46: (-165, 165),
    47: (-185, 0),
    48: (-100, 40),
    49: (100, -40),
}
LAYOUT = digest(
    canonical(
        dict(
            dictionary="DICT_4X4_50",
            side_mm=SIDE_MM,
            centers_mm=SURVEY,
            witness=WITNESS,
        )
    )
)
INLIER_MM = 1.6
MIN_TAGS = 5


@dataclass(frozen=True)
class Change:
    """Column-vector transform on the table in millimetres."""

    xy_mm: tuple[float, float] = (0.0, 0.0)
    yaw_rad: float = 0.0

    def __post_init__(self):
        if len(self.xy_mm) != 2 or not all(
            isfinite(v) for v in (*self.xy_mm, self.yaw_rad)
        ):
            raise ValueError("non-finite table transform")

    def rotation(self):
        c, s = cos(self.yaw_rad), sin(self.yaw_rad)
        return np.array([[c, -s], [s, c]])

    def apply(self, points):
        return np.asarray(points) @ self.rotation().T + self.xy_mm

    def compose(self, first):
        return Change(
            tuple(map(float, self.apply(first.xy_mm))), first.yaw_rad + self.yaw_rad
        )

    def distance(self, other=None):
        """Exact maximum separation on a centered disk for two planar maps."""
        if other is None:
            other = Change()
        return hypot(*np.subtract(self.xy_mm, other.xy_mm)) + 2 * DISK_MM * abs(
            sin((self.yaw_rad - other.yaw_rad) * 0.5)
        )


@dataclass(frozen=True)
class Mark:
    code: int
    pixels: list
    center_mm: tuple[float, float]


@dataclass(frozen=True)
class View:
    sensor_id: str
    calibration_id: str
    marks: tuple[Mark, ...]
    issue: str = ""

    def centers(self):
        return {p.code: p.center_mm for p in self.marks}


@dataclass(frozen=True)
class Evidence:
    decision: str
    reason: str
    support: tuple[int, ...] = ()
    estimate: Change | None = None
    rms_mm: float | None = None
    camera_gap_mm: float | None = None
    leave_one_out_mm: float | None = None
    max_witness_mm: float | None = None
    scale_mm: float | None = None

    @property
    def candidate(self):
        if self.decision == "hold":
            return None
        if self.decision == "consistent":
            return Change()
        if self.decision == "review" and self.estimate is not None:
            return self.estimate
        raise ValueError("unknown calibration decision")


def decode(image):
    if image.dtype != np.uint8 or image.shape != (SIZE, SIZE):
        raise ValueError("expected a rectified monochrome image")
    dictionary = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
    params = cv.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 3
    params.cornerRefinementMinAccuracy = 0.005
    corners, ids, _ = cv.aruco.ArucoDetector(dictionary, params).detectMarkers(image)
    if ids is None:
        return ()
    return tuple(
        (int(code), points.reshape(4, 2).astype(float))
        for code, points in zip(ids.ravel(), corners, strict=True)
    )


def table(points, focal, rig):
    """Intersect optical rays with local z=0. Input is a 4x rectified crop."""
    if (
        points.shape != (4, 2)
        or not np.isfinite(points).all()
        or points.min() < 0
        or points.max() > SIZE - 1
    ):
        raise ValueError("marker corner coordinates")
    rotation, t = rig.rotation, rig.translation
    if (
        not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-7)
        or np.linalg.det(rotation) < 0.99999
        or rotation[2, 2] > -0.70
        or not 0.50 <= t[2] <= 0.92
        or np.linalg.norm(t[:2]) > 0.08
    ):
        raise ValueError("unsupported table camera")
    origin = -rotation.T @ t
    rays = (
        np.column_stack(((points - (SIZE - 1) / 2) / (4 * focal), np.ones(4)))
        @ rotation
    )
    if origin[2] <= 0 or rays[:, 2].max() >= -0.1:
        raise ValueError("table rays outside support")
    return 1000.0 * (origin[:2] - origin[2] * rays[:, :2] / rays[:, 2:])


def view(camera, detections):
    sensor, key, f, rig = geometry(camera)
    codes = [code for code, _ in detections]
    if len(codes) != len(set(codes)) or any(k not in SURVEY for k in codes):
        return View(sensor, key, (), "unexpected_marker")
    marks = []
    for code, pixels in sorted(detections, key=lambda v: v[0]):
        xy = table(pixels, f, rig)
        # A decoded square must still have the expected physical size.
        sides = np.linalg.norm(xy - np.roll(xy, 1, axis=0), axis=1)
        diagonal = np.linalg.norm(xy[:2] - xy[2:], axis=1)
        if (
            max(abs(sides - SIDE_MM)) > 3.0
            or max(abs(diagonal - SIDE_MM * sqrt(2))) > 4.0
        ):
            continue
        marks.append(Mark(code, pixels.tolist(), tuple(map(float, xy.mean(0)))))
    return View(sensor, key, tuple(marks))


def rigid(a, b):
    """Least-squares planar translation and rotation with no scale or reflection."""
    if (
        a.shape != b.shape
        or a.ndim != 2
        or a.shape[1] != 2
        or len(a) < 2
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("registration correspondences")
    x = a - a.mean(0)
    y = b - b.mean(0)
    cross = x.T @ y
    sine = cross[0, 1] - cross[1, 0]
    cosine = cross.trace()
    if hypot(sine, cosine) < 1.0:
        raise ValueError("degenerate registration")
    rotation = Change(yaw_rad=atan2(sine, cosine))
    return Change(
        tuple(map(float, b.mean(0) - rotation.apply(a.mean(0)))), rotation.yaw_rad
    )


def consensus(values, target):
    """Count each unique marker once, requiring all available cameras to agree."""
    mean = values.mean(0)
    best, keep = (-1, -np.inf), []
    for pair in combinations(range(len(mean)), 2):
        idx = list(pair)
        if np.linalg.norm(mean[idx[0]] - mean[idx[1]]) < 50.0:
            continue
        fit = rigid(mean[idx], target[idx])
        errors = np.linalg.norm(fit.apply(values) - target, axis=2)
        support = np.flatnonzero(errors.max(0) <= INLIER_MM)
        if len(support) < MIN_TAGS:
            continue
        rank = (len(support), -float(np.square(errors[:, support]).mean()))
        if rank > best:
            best, keep = rank, support.tolist()
    return keep


def assess(views, *, witnesses=True, monocular=False):
    """Use the first camera alone or omit independent checks for study controls."""
    if len(views) != 2 or any(
        len({getattr(v, k) for v in views}) != 2
        for k in ("sensor_id", "calibration_id")
    ):
        raise ValueError("expected two bound camera views")
    eyes = views[:1] if monocular else views
    for v in eyes:
        if v.issue:
            return Evidence("hold", v.issue)
    centers = [v.centers() for v in eyes]
    common = set.intersection(*(set(m) for m in centers))
    ids = [k for k in PLATE if k in common]
    if len(ids) < MIN_TAGS:
        return Evidence("hold", "missing_plate")
    values = np.array([[m[k] for k in ids] for m in centers], float)
    target = np.array([SURVEY[k] for k in ids], float)
    if not np.isfinite(values).all():
        raise ValueError("invalid marker center")
    selected = consensus(values, target)
    support = tuple(ids[i] for i in selected)
    if len(support) < MIN_TAGS:
        return Evidence("hold", "inconsistent_plate", support)
    points = values[:, selected]
    target = target[selected]
    spread = np.linalg.svd(target - target.mean(0), compute_uv=False)[-1] / sqrt(
        len(support)
    )
    if spread < 65:
        return Evidence("hold", "weak_geometry", support)
    mean = points.mean(0)
    fit = rigid(mean, target)
    residual = np.linalg.norm(fit.apply(points) - target, axis=2)
    if residual.max() > INLIER_MM:
        return Evidence("hold", "unstable_refit", support)
    first, last = (rigid(v, target) for v in (points[0], points[-1]))
    gap = first.distance(last)
    leave = max(
        fit.distance(rigid(np.delete(mean, i, 0), np.delete(target, i, 0)))
        for i in range(len(support))
    )
    rms = float(np.sqrt(np.square(residual).mean()))
    info = dict(
        support=support,
        estimate=fit,
        rms_mm=rms,
        camera_gap_mm=gap,
        leave_one_out_mm=leave,
    )
    if gap > 1.2 or leave > 0.8:
        return Evidence("hold", "unstable_fit", **info)
    if hypot(*fit.xy_mm) > 16 or abs(fit.yaw_rad) > radians(2.5):
        return Evidence("hold", "outside_range", **info)
    if witnesses:
        if not set(WITNESS).issubset(common):
            return Evidence("hold", "missing_witness", **info)
        error = max(
            hypot(*(fit.apply(m[k]) - SURVEY[k])) for m in centers for k in WITNESS
        )
        info["max_witness_mm"] = error
        if error > 1.5:
            return Evidence("hold", "witness_mismatch", **info)
        info["scale_mm"] = 0.16 + sqrt(
            rms**2 / len(support) + (gap / 2) ** 2 + leave**2 + (error / 2) ** 2
        )
    if fit.distance() <= 0.75:
        return Evidence("consistent", "small_change", **info)
    return Evidence("review", "calibration_change", **info)


def inspect(cameras, images):
    """Default diagnostic. Neither ablation can be requested here."""
    if len(images) != 2 or len(cameras) != 2:
        raise ValueError("two auxiliary images required")
    if np.array_equal(images[0], images[1]):
        raise ValueError("repeated auxiliary image")
    views = tuple(view(c, decode(x)) for c, x in zip(cameras, images, strict=True))
    return views, assess(views)
