"""Two-view registration of a vertical practice keyboard, in the arm frame."""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2 as cv
import numpy as np

from ..clock import Stamp
from ..records import natural, identifier, finite
from .arm import Target

SIZE = (960, 540)
K = np.array([[1010.0, 0.0, 479.5], [0.0, 1010.0, 269.5], [0.0, 0.0, 1.0]])
# Board and camera columns point right, down, into the panel, in arm coordinates.
LEVEL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
CAMERAS = (np.array([0.14, 0.06, 0.53]), np.array([0.14, -0.06, 0.53]))
MARKERS = {
    20: (-0.128, -0.056),
    21: (0.128, -0.056),
    22: (0.128, 0.056),
    23: (-0.128, 0.056),
}
CORNERS = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * 0.010
KEYS = {
    letter: ((i - (len(row) - 1) / 2) * 0.019, (j - 1) * 0.019)
    for j, row in enumerate(("QWERTYUIOP", "ASDFGHJKL", "ZXCVBNM"))
    for i, letter in enumerate(row)
}
REFERENCE = np.array(
    [[x, y, 0.0] for center in MARKERS.values() for x, y in (CORNERS + center)]
)


@dataclass(frozen=True, slots=True)
class Panel:
    rotation: np.ndarray
    center: np.ndarray

    def __post_init__(self):
        if (
            self.rotation.shape != (3, 3)
            or self.center.shape != (3,)
            or not np.isfinite(self.center).all()
            or not np.isfinite(self.rotation).all()
            or abs(np.linalg.det(self.rotation) - 1) > 1e-6
            or not np.allclose(self.rotation.T @ self.rotation, np.eye(3), atol=1e-6)
        ):
            raise ValueError("panel_transform")
        for name in ("center", "rotation"):
            value = np.array(getattr(self, name), dtype=float, copy=True)
            value.flags.writeable = False
            object.__setattr__(self, name, value)

    def point(self, uv, depth=0.0) -> tuple[float, float, float]:
        return tuple(map(float, self.center + self.rotation @ np.array([*uv, depth])))

    def goal(self, letter: str) -> Target:
        if letter not in KEYS:
            raise ValueError("unknown_key")
        return Target(
            self.point(KEYS[letter]),
            tuple(map(float, self.rotation[:, 2])),
            math.radians(13.0),
        )


@dataclass(frozen=True, slots=True)
class Pair:
    left: np.ndarray
    right: np.ndarray
    first: Stamp
    second: Stamp
    seq: int
    calibration: str


@dataclass(frozen=True, slots=True)
class Registration:
    panel: Panel
    capture: Stamp
    seq: int
    rms_px: float
    max_px: float
    holdout_px: float
    lateral_bound_m: float

    def validate(self, ms, epoch, previous):
        if (
            natural(self.seq, 1) <= natural(previous)
            or self.capture.age(ms, epoch) >= 70
            or not finite(
                self.rms_px, self.max_px, self.holdout_px, self.lateral_bound_m
            )
            or not 0 <= self.rms_px <= 0.85
            or not 0 <= self.max_px <= 1.65
            or not 0 <= self.holdout_px <= 1.7
            or not 0 < self.lateral_bound_m <= 0.003
        ):
            raise ValueError("stale_or_uncertain_board")


def project(points, origin):
    camera = (points - origin) @ LEVEL
    if np.any(camera[:, 2] <= 0):
        raise ValueError("behind_camera")
    xy = camera @ K.T
    return xy[:, :2] / xy[:, 2:]


def _corners(image):
    if image.dtype != np.uint8 or image.shape != SIZE[::-1]:
        raise ValueError("keyboard_image")
    d = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
    if hasattr(cv.aruco, "ArucoDetector"):
        polygons, ids, _ = cv.aruco.ArucoDetector(d).detectMarkers(image)
    else:
        polygons, ids, _ = cv.aruco.detectMarkers(image, d)
    if (
        ids is None
        or len(ids) != 4
        or set(map(int, np.asarray(ids).reshape(-1))) != set(MARKERS)
    ):
        raise ValueError("corner_identity")
    by_id = {
        int(key): p.reshape((4, 2)).copy()
        for key, p in zip(np.asarray(ids).reshape(-1), polygons)
    }
    corners = np.vstack([by_id[key] for key in MARKERS])
    criteria = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 30, 0.005)
    fitted = cv.cornerSubPix(image, corners, (4, 4), (-1, -1), criteria)
    return fitted.astype(float)


def _rigid(a, b):
    da = a - a.mean(0)
    db = b - b.mean(0)
    u, s, vh = np.linalg.svd(da.T @ db)
    if s[1] < 0.001:
        raise ValueError("unobservable_board")
    rot = vh.T @ np.diag([1.0, 1.0, np.linalg.det(vh.T @ u.T)]) @ u.T
    return Panel(rot, b.mean(0) - rot @ a.mean(0))


def _bundle(uv, model, initial):
    """Joint reprojection refinement. Rotation increments use the arm frame."""
    rot, center = initial.rotation, initial.center
    for _ in range(7):
        rotated = model @ rot.T
        points = rotated + center
        jac = []
        residual = []
        dx, dy, dz = rotated.T
        dr = np.zeros((len(points), 3, 6))
        dr[:, :, :3] = np.eye(3)
        dr[:, 0, 4] = dz
        dr[:, 0, 5] = -dy
        dr[:, 1, 3] = -dz
        dr[:, 1, 5] = dx
        dr[:, 2, 3] = dy
        dr[:, 2, 4] = -dx
        for obs, camera in zip(uv, CAMERAS):
            xy = project(points, camera)
            residual.append(obs - xy)
            z = points[:, 0] - camera[0]
            p = np.zeros((len(points), 2, 3))
            p[:, 0, 0] = -(xy[:, 0] - K[0, 2]) / z
            p[:, 1, 0] = -(xy[:, 1] - K[1, 2]) / z
            p[:, 0, 1] = -K[0, 0] / z
            p[:, 1, 2] = -K[1, 1] / z
            jac.append(np.einsum("nij,njk->nik", p, dr))
        a = np.vstack(jac).reshape((-1, 6))
        b = np.vstack(residual).reshape(-1)
        delta, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
        if rank != 6 or not np.isfinite(delta).all():
            raise ValueError("invalid_registration")
        center = center + delta[:3]
        rot = cv.Rodrigues(delta[3:])[0] @ rot
        if np.linalg.norm(delta) < 1e-9:
            break
    return Panel(rot, center)


def register(pair: Pair, ms: int, epoch: int) -> Registration:
    natural(pair.seq, 1)
    if identifier(pair.calibration) != "panel-stereo-v1":
        raise ValueError("rig_calibration")
    a, b = pair.first, pair.second
    clock_error = a.error_ms + b.error_ms
    if (
        abs(a.ms - b.ms) > 10
        or clock_error > 2
        or max(a.age(ms, epoch), b.age(ms, epoch)) >= 70
    ):
        raise ValueError("stereo_time")
    capture = Stamp(epoch, min(a.ms, b.ms), clock_error)
    uv = np.stack([_corners(pair.left), _corners(pair.right)])
    delta = uv[0] - uv[1]
    if np.max(np.abs(delta[:, 1])) > 1.5 or np.min(delta[:, 0]) < 100:
        raise ValueError("rectification")
    depth = K[0, 0] * 0.12 / delta[:, 0]
    xyz = np.column_stack(
        [
            depth + 0.14,
            0.06 - (uv[0, :, 0] - K[0, 2]) * depth / K[0, 0],
            0.53 - (uv[0, :, 1] - K[1, 2]) * depth / K[1, 1],
        ]
    )
    # Reserve the fourth marker for an independent geometric check before
    # fitting the final pose with all corners.
    initial = _rigid(REFERENCE[:12], xyz[:12])
    fit = _bundle(uv[:, :12], REFERENCE[:12], initial)
    check = REFERENCE[12:] @ fit.rotation.T + fit.center
    hold = max(
        float(np.max(np.linalg.norm(project(check, o) - p[12:], axis=1)))
        for o, p in zip(CAMERAS, uv)
    )
    if hold > 1.7:
        raise ValueError("held_marker")
    final = _bundle(uv, REFERENCE, fit)
    projected = REFERENCE @ final.rotation.T + final.center
    err = np.concatenate(
        [np.linalg.norm(project(projected, o) - p, axis=1) for o, p in zip(CAMERAS, uv)]
    )
    rms = float(np.sqrt(np.mean(err**2)))
    peak = float(err.max())
    if (
        rms > 0.85
        or peak > 1.65
        or final.rotation[0, 2] < 0.985
        or not 0.50 <= final.center[0] <= 0.73
    ):
        raise ValueError("panel_reprojection")
    # Fixture budget only. Includes 1 mm mechanical reserve outside this bound.
    bound = (
        0.00070
        + 0.00045
        + 0.00045
        + max(peak, hold) * float(depth.max()) / K[0, 0]
        + 0.005 * capture.age(ms, epoch) / 1000
    )
    result = Registration(final, capture, pair.seq, rms, peak, hold, float(bound))
    result.validate(ms, epoch, 0)
    return result
