"""Estimate the center of a known equilateral three-face practice post.

The horizontal rig and equal faces are explicit fixture assumptions. Independent
depth and square-size checks apply to every decoded candidate. The original
single-board observer retains its one-marker contract.
"""

from dataclasses import dataclass
import math

import cv2 as cv
import numpy as np

from .post_observation import Camera, Rejected, _candidates, _estimate, _refined


@dataclass(frozen=True)
class Center:
    optical_m: tuple[float, float, float]
    faces: int
    max_pixel_rms: float
    max_depth_residual_m: float
    max_plane_rms_m: float
    max_center_gap_m: float


def _normal(depth, camera, corners, center):
    # Sample only the inner part of this face. Backproject onto calibrated
    # rays and fit 1/z = a*x_normalized + b*y_normalized + c.
    edges = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], np.float32)
    xy = np.linspace(-0.78, 0.78, 15, dtype=np.float32)
    uv = np.stack(np.meshgrid(xy, xy), axis=-1)
    h = cv.getPerspectiveTransform(edges, corners.astype(np.float32))
    pixels = np.rint(cv.perspectiveTransform(uv, h)).astype(int).reshape(-1, 2)
    pixels = np.unique(pixels, axis=0)
    u, v = pixels.T
    if (
        u.min() < 0
        or v.min() < 0
        or u.max() >= camera.width
        or v.max() >= camera.height
    ):
        raise Rejected("plane_outside")
    z = depth[v, u].astype(float)
    ok = np.isfinite(z) & (z > 0) & (np.abs(z - center[2]) < 0.11)
    if np.count_nonzero(ok) < max(60, 0.82 * len(ok)):
        raise Rejected("plane_coverage")
    z = z[ok]
    a = np.column_stack(
        (
            (u[ok] - camera.cx) / camera.fx,
            (v[ok] - camera.cy) / camera.fy,
            np.ones_like(z),
        )
    )
    inv = 1 / z
    coef, _, rank, _ = np.linalg.lstsq(a, inv, rcond=None)
    if rank != 3 or not np.isfinite(coef).all() or np.linalg.norm(coef) < 1e-8:
        raise Rejected("plane_fit")
    normal = coef / np.linalg.norm(coef)
    # Inward normal is nearly horizontal in the level practice camera.
    if abs(normal[1]) > 0.15 or normal[2] < 0.20:
        raise Rejected("plane_orientation")
    errors = (a @ normal) * z - 1 / np.linalg.norm(coef)
    rms = float(np.sqrt(np.mean(errors**2)))
    if rms > 0.009 or abs(np.dot(normal, center) - 1 / np.linalg.norm(coef)) > 0.012:
        raise Rejected("plane_residual")
    return normal, rms


def _thin_face(poly, center, normal, camera, depth, edge_m, face_m):
    """Check a grazing second face without treating it as an independent pose."""
    corners = poly.reshape(4, 2)
    if np.min(np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1)) < 5:
        raise Rejected("undersampled")
    angle = math.atan2(normal[0], normal[2])
    for delta in (-math.tau / 3, math.tau / 3):
        s, c = math.sin(angle + delta), math.cos(angle + delta)
        inward = np.array([s, 0.0, c])
        face = center - inward * (face_m / (2 * math.sqrt(3)))
        if inward @ face <= 0:
            continue
        steps = np.array([[-c, -1, s], [c, -1, -s], [c, 1, -s], [-c, 1, s]])
        vertices = face + steps * edge_m / 2
        if np.min(vertices[:, 2]) <= 0:
            continue
        uv = vertices @ camera.matrix().T
        projected = uv[:, :2] / uv[:, 2:]
        residuals = np.linalg.norm(projected - corners, axis=1)
        if np.max(residuals) > 3:
            continue
        u, v = np.rint(corners.mean(axis=0)).astype(int)
        if not (1 <= u < camera.width - 1 and 1 <= v < camera.height - 1):
            continue
        patch = depth[v - 1 : v + 2, u - 1 : u + 2]
        if np.isfinite(patch).all() and np.max(np.abs(patch - face[2])) < 0.045:
            return float(np.sqrt(np.mean(residuals**2)))
    raise Rejected("different_posts")


def observe_prism(
    gray, depth_m, camera: Camera, marker_id: int, edge_m: float, face_m: float
) -> Center:
    """Return one axis position only when decoded faces support a single post."""
    if (
        type(marker_id) is not int
        or not 0 <= marker_id < 50
        or not all(
            type(a) in (float, int) and math.isfinite(a) for a in (edge_m, face_m)
        )
        or not 0 < edge_m < face_m
    ):
        raise ValueError("expected a calibrated prism profile")
    if gray.shape != (camera.height, camera.width) or gray.dtype != np.uint8:
        raise Rejected("image_format")
    if depth_m.shape != gray.shape or depth_m.dtype not in (np.float32, np.float64):
        raise Rejected("depth_format")
    try:
        try:
            polygons, ids = _candidates(gray)
        except Rejected as exc:
            if str(exc) != "no_marker":
                raise
            polygons, ids = _candidates(cv.convertScaleAbs(gray, alpha=3.5))
        if len(ids) != len(polygons) or len(ids) not in (1, 2):
            raise Rejected("multiple_markers")
        if any(int(i) != marker_id for i in ids):
            raise Rejected("wrong_marker")
        centers = []
        normals = []
        residuals = []
        thin = []
        for poly in polygons:
            try:
                x0, y0, w, h = cv.boundingRect(poly)
                # Estimate white level inside the candidate. Amplify only for
                # edge fitting, retaining the original registered depth.
                roi = gray[y0 : y0 + h, x0 : x0 + w]
                peak = float(np.quantile(roi, 0.85))
                fit = (
                    cv.convertScaleAbs(gray, alpha=min(4.0, 175.0 / max(peak, 1.0)))
                    if peak < 100
                    else gray
                )
                corners, side = _refined(fit, poly)
            except Rejected as exc:
                if str(exc) != "undersampled":
                    raise
                thin.append(poly)
                continue
            estimate = _estimate(depth_m, camera, edge_m, corners, side)
            try:
                normal, rms = _normal(depth_m, camera, corners, estimate.optical_m)
            except Rejected as exc:
                lengths = np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1)
                # At grazing incidence a decoded second face can be wide in
                # pixels yet too oblique to support a reliable plane normal.
                if str(exc) != "plane_orientation" or min(lengths) > 0.30 * max(
                    lengths
                ):
                    raise
                thin.append(poly)
                continue
            normals.append(normal)
            centers.append(
                np.asarray(estimate.optical_m) + normal * (face_m / (2 * math.sqrt(3)))
            )
            residuals.append(
                (estimate.rms_px, abs(estimate.pnp_z_m - estimate.optical_m[2]), rms)
            )
    except (cv.error, np.linalg.LinAlgError) as exc:
        raise Rejected("vision_error") from exc
    if not centers:
        raise Rejected("undersampled")
    if thin:
        _thin_face(thin[0], centers[0], normals[0], camera, depth_m, edge_m, face_m)
    gap = 0.0
    if len(centers) == 2:
        gap = float(np.linalg.norm(centers[0] - centers[1]))
        if gap > 0.04 or abs(np.dot(normals[0], normals[1]) + 0.5) > 0.18:
            raise Rejected("different_posts")
    return Center(
        tuple(map(float, np.mean(centers, axis=0))),
        len(centers),
        *map(float, np.max(residuals, axis=0)),
        gap,
    )
