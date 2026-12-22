"""Metric stereo PnP with explicit direction and disconnected tracking failures."""

from __future__ import annotations
from dataclasses import dataclass
import math

import cv2 as cv
import numpy as np

from stereo_quality.data import Stereo
from .sparse import Tracks


class Lost(ValueError):
    """Do not compose an increment across this interval."""


def intrinsic(cam: Stereo):
    return np.array(
        [[cam.f_px, 0.0, cam.cx_px], [0.0, cam.f_px, cam.cy_px], [0.0, 0.0, 1.0]]
    )


def bearings(cam: Stereo, pixels):
    return np.column_stack(
        ((pixels - [cam.cx_px, cam.cy_px]) / cam.f_px, np.ones(len(pixels)))
    )


def transform(r, t):
    pose = np.eye(4)
    pose[:3, :3] = r
    pose[:3, 3] = np.asarray(t).reshape(3)
    return pose


def invert(pose):
    rotation = pose[:3, :3].T
    return transform(rotation, -rotation @ pose[:3, 3])


def apply(pose, points):
    return points @ pose[:3, :3].T + pose[:3, 3]


def project(cam: Stereo, xyz):
    return xyz[:, :2] * (cam.f_px / xyz[:, 2, None]) + [cam.cx_px, cam.cy_px]


@dataclass(frozen=True)
class Estimate:
    current_from_previous: np.ndarray
    candidates: int
    inliers: int
    stereo_inliers: int
    cells: int
    median_px: float
    p95_px: float
    method: str

    @property
    def previous_from_current(self):
        return invert(self.current_from_previous)


def points(cam, tracks):
    if (
        tracks.left.shape != (len(tracks), 2)
        or tracks.next_left.shape != tracks.left.shape
        or any(
            v.shape != (len(tracks),)
            for v in (tracks.disparity, tracks.next_disparity, tracks.fb)
        )
        or any(
            not np.isfinite(v).all()
            for v in (tracks.left, tracks.next_left, tracks.disparity, tracks.fb)
        )
        or np.isinf(tracks.next_disparity).any()
        or np.any(tracks.fb < 0)
    ):
        raise Lost("malformed_tracks")
    denom = tracks.disparity + cam.offset_px
    if np.any(denom <= 0.0) or np.any(tracks.disparity < 0.0):
        raise Lost("invalid_scale")
    return bearings(cam, tracks.left) * (cam.f_px * cam.baseline_m / denom[:, None])


def initial(cam: Stereo, tracks: Tracks):
    if len(tracks) < 12:
        raise Lost("insufficient_tracks")
    obj = points(cam, tracks)
    k = intrinsic(cam)
    try:
        ok, rot, t, consensus = cv.solvePnPRansac(
            obj,
            tracks.next_left,
            k,
            None,
            iterationsCount=300,
            reprojectionError=2.0,
            confidence=0.999,
            flags=cv.SOLVEPNP_AP3P,
        )
        if not ok or consensus is None or consensus.size < 12:
            raise Lost("no_consensus")
        idx = consensus.ravel()
        rot, t = cv.solvePnPRefineLM(obj[idx], tracks.next_left[idx], k, None, rot, t)
    except cv.error as exc:
        raise Lost("pnp") from exc
    return transform(cv.Rodrigues(rot)[0], t)


def screen(cam, tracks, estimate, method):
    """Conservative geometric diagnostics. Pairwise eligibility is not global accuracy."""
    m = estimate[:3, :3]
    if (
        not np.isfinite(estimate).all()
        or np.linalg.norm(estimate[:3, 3]) > 1.5
        or not np.allclose(m.T @ m, np.eye(3), rtol=0.0, atol=1e-5)
        or np.linalg.det(m) < 0.99999
        or np.trace(m) < 1.0 + 2 * math.cos(0.6)
    ):
        raise Lost("step_bounds")
    predicted = apply(estimate, points(cam, tracks))
    with np.errstate(divide="ignore", invalid="ignore"):
        errors = np.linalg.norm(project(cam, predicted) - tracks.next_left, axis=1)
        sf = cam.f_px * cam.baseline_m / predicted[:, 2] - cam.offset_px
    valid = (predicted[:, 2] > 0.25) & (errors < 2.0)
    support = valid & (np.abs(sf - tracks.next_disparity) <= 1.2)
    p = tracks.left[valid]
    bins = np.floor(p * [4 / cam.width, 3 / cam.height]).astype(np.int32)
    cells = len(np.unique(bins[:, 0] + 4 * bins[:, 1]))
    if len(p) < max(12, 0.25 * len(tracks)) or cells < 3:
        raise Lost("poor_distribution")
    if np.count_nonzero(support) < 8:
        raise Lost("insufficient_second_view")
    median, p95 = np.percentile(errors[valid], [50, 95])
    return Estimate(
        estimate,
        len(tracks),
        len(p),
        int(support.sum()),
        cells,
        float(median),
        float(p95),
        method,
    )


def solve(cam, tracks, method="pnp"):
    pose = initial(cam, tracks)
    if method == "stereo":
        from .refine import refine

        pose = refine(cam, tracks, pose)
    elif method != "pnp":
        raise ValueError("odometry_method")
    return screen(cam, tracks, pose, method)
