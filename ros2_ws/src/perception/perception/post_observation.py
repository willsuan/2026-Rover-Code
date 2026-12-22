"""
Estimate the center of a single post marker in a rectified optical frame.

This module has no ROS dependencies. It handles already paired sensor data.
Depth is registered *axial Z* in metres. The output carries no orientation.
"""

from dataclasses import dataclass
from math import isfinite

import cv2 as cv
import numpy as np


class Rejected(ValueError):
    """The observation is unavailable, ambiguous or geometrically inconsistent."""


@dataclass(frozen=True)
class Camera:
    """Intrinsics of the active, rectified left image at its current resolution."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def __post_init__(self):
        for n in (self.width, self.height):
            if type(n) is not int or n <= 0:
                raise ValueError('invalid image dimensions')
        for x in (self.fx, self.fy, self.cx, self.cy):
            if type(x) not in (int, float) or not isfinite(x):
                raise ValueError('invalid camera parameters')
        if min(self.fx, self.fy) <= 0 or not (
            0 <= self.cx < self.width and 0 <= self.cy < self.height
        ):
            raise ValueError('invalid focal length or principal point')

    def matrix(self):
        """Return the projection matrix for undistorted left-camera pixels."""
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], float)


@dataclass(frozen=True)
class Observation:
    """Metric position and diagnostics for evaluating a candidate."""

    optical_m: tuple[float, float, float]
    pnp_z_m: float
    rms_px: float
    depth_fraction: float
    depth_mad_m: float


_FRACTIONS = np.linspace(-0.32, 0.32, 12, dtype=np.float32)
_OFFSETS = np.linspace(-2.5, 2.5, 15, dtype=np.float32)
_CENTERS = (_OFFSETS[1:] + _OFFSETS[:-1]) * 0.5
# Lift dark cells during decoding. Fit boundaries on the original pixels so the
# photometric transform does not shift the location of subpixel transitions.
_DECODE_LUT = np.rint((np.arange(256) / 255) ** 0.45 * 255).astype(np.uint8)


def _cross(a, b):
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def _refine_edges(gray, corners):
    """
    Fit four lines to the white-to-black transitions around the marker.

    At small pixel sizes, a subpixel corner can drift toward the interior.
    Sample along each edge away from the corners. Intersect adjacent fits to
    reduce that bias. Keep the subpixel estimate on weak or inconsistent fits.
    """
    end = np.roll(corners, -1, axis=0)
    edge = end - corners
    lengths = np.linalg.norm(edge, axis=1)
    if np.any(lengths < 10):
        return corners
    # Detector points are in clockwise image order. Normals point inward.
    normal = np.stack((-edge[:, 1], edge[:, 0]), axis=1) / lengths[:, None]
    mid = (end + corners) * 0.5
    center = mid[:, None, :] + edge[:, None, :] * _FRACTIONS[None, :, None]
    xy = center[:, :, None, :] + normal[:, None, None, :] * _OFFSETS[None, None, :, None]
    samples = cv.remap(gray, xy.reshape(-1, len(_OFFSETS), 2), None, cv.INTER_LINEAR,
                       borderMode=cv.BORDER_REPLICATE)
    values = samples.reshape(4, len(_FRACTIONS), -1).astype(np.float32)
    strength = np.maximum(0, values[:, :, :-1] - values[:, :, 1:])
    contrast = strength.sum(axis=2)
    if np.any(contrast < 25) or np.any(np.median(contrast, axis=1) < 40):
        return corners
    # Edge samples are symmetric, so the least-squares intercept is the mean.
    shift = (strength @ _CENTERS) / contrast
    slope = (shift @ _FRACTIONS) / (_FRACTIONS @ _FRACTIONS)
    point = mid + normal * shift.mean(axis=1)[:, None]
    direction = edge + normal * slope[:, None]
    previous = np.roll(direction, 1, axis=0)
    denom = _cross(direction, previous)
    if np.any(np.abs(denom) < 1):
        return corners
    offset = _cross(np.roll(point, 1, axis=0) - point, previous) / denom
    refined = point + direction * offset[:, None]
    if np.max(np.linalg.norm(refined - corners, axis=1)) >= 2:
        return corners
    return refined


def _candidates(gray, window=13):
    aruco = cv.aruco
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    normalized = cv.LUT(gray, _DECODE_LUT)
    if hasattr(aruco, 'ArucoDetector'):
        parameters = aruco.DetectorParameters()
        # One threshold window selected on the 720p stationary practice set.
        # Still scan the full image, including any conflicting second ID.
        parameters.adaptiveThreshWinSizeMin = window
        parameters.adaptiveThreshWinSizeMax = window
        corners, ids, _ = aruco.ArucoDetector(dictionary, parameters).detectMarkers(normalized)
    else:
        corners, ids, _ = aruco.detectMarkers(normalized, dictionary)
    if ids is None:
        raise Rejected('no_marker')
    return corners, np.asarray(ids).reshape(-1)


def _marker(gray, marker_id):
    corners, ids = _candidates(gray)
    if np.size(ids) != 1 or len(corners) != 1:
        raise Rejected('multiple_markers')
    # Python bindings return either (N, 1) or (N,) depending on the build.
    if int(np.asarray(ids).item()) != marker_id:
        raise Rejected('wrong_marker')
    return _refined(gray, corners[0])


def _refined(gray, candidate):
    pixels = candidate.reshape(4, 2).copy()
    side = float(np.min(np.linalg.norm(pixels - np.roll(pixels, 1, axis=0), axis=1)))
    if side < 12:
        raise Rejected('undersampled')
    w = min(4, max(1, int(side / 9)))
    criteria = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 25, 0.01)
    pixels = cv.cornerSubPix(gray, pixels, (w, w), (-1, -1), criteria)
    return _refine_edges(gray, pixels), side


def _center_depth(depth, uv, side):
    # Scale a central patch with the smallest apparent side to avoid border pixels.
    x, y = np.rint(uv).astype(int)
    half = max(2, int(0.18 * side))
    h, w = depth.shape
    if min(x, y) < half or x + half >= w or y + half >= h:
        raise Rejected('patch_outside')
    patch = depth[y - half:y + half + 1, x - half:x + half + 1]
    valid = patch[np.isfinite(patch) & (patch > 0)]
    fraction = valid.size / patch.size
    if fraction < 0.80:
        raise Rejected('sparse_depth')
    z = float(np.median(valid))
    mad = float(np.median(np.abs(valid - z)))
    low, high = np.quantile(valid, [0.10, 0.90])
    if mad > 0.025 or high - low > 0.10:
        raise Rejected('mixed_depth')
    return z, fraction, mad


def observe_post(gray, depth_m, camera, marker_id, edge_m):
    """
    Localize one known black marker square and cross-check its scale.

    Use the measured corner-to-corner side length, excluding the white border.
    The single-target restriction is intentional for the stationary fixture.
    Raise Rejected on any unsupported frame or failed quality check.
    """
    if type(marker_id) is not int or not 0 <= marker_id < 50:
        raise ValueError('unknown 4x4_50 marker ID')
    if type(edge_m) not in (int, float) or not isfinite(edge_m) or edge_m <= 0:
        raise ValueError('invalid marker edge')
    if gray.shape != (camera.height, camera.width) or gray.dtype != np.uint8:
        raise Rejected('image_format')
    if depth_m.shape != gray.shape or depth_m.dtype not in (np.float32, np.float64):
        raise Rejected('depth_format')

    try:
        corners, side = _marker(gray, marker_id)
    except cv.error as exc:
        raise Rejected('vision_error') from exc
    return _estimate(depth_m, camera, edge_m, corners, side)


def _estimate(depth_m, camera, edge_m, corners, side):
    k = camera.matrix()
    try:
        a = edge_m / 2
        obj = np.array([[-a, a, 0], [a, a, 0], [a, -a, 0], [-a, -a, 0]], float)
        ok, rot, pos = cv.solvePnP(obj, corners.astype(float), k, None)
        if not ok or not np.isfinite(rot).all() or not np.isfinite(pos).all():
            raise Rejected('pnp_failed')
        if np.any((obj @ cv.Rodrigues(rot)[0].T)[:, 2] + pos[2, 0] <= 0):
            raise Rejected('behind_camera')
        projected = cv.projectPoints(obj, rot, pos, k, None)[0].reshape(4, 2)
        rms = float(np.sqrt(np.mean(np.sum((projected - corners) ** 2, axis=1))))
        if not isfinite(rms) or rms > 2.0:
            raise Rejected('reprojection')
        # A pixel-space average of the corners is biased for oblique views.
        transform = cv.getPerspectiveTransform(obj[:, :2].astype('float32'), corners)
        uv = cv.perspectiveTransform(np.zeros((1, 1, 2), np.float32), transform).reshape(2)
    except cv.error as exc:
        raise Rejected('vision_error') from exc

    if not np.isfinite(uv).all():
        raise Rejected('invalid_center')
    z, fraction, mad = _center_depth(depth_m, uv, side)
    pnp_z = float(pos[2, 0])
    # A fixed 8 cm limit alone can hide a large fractional scale error nearby.
    if abs(z - pnp_z) > min(0.08, 0.02 * z):
        raise Rejected('range_disagreement')
    x = (float(uv[0]) - camera.cx) * z / camera.fx
    y = (float(uv[1]) - camera.cy) * z / camera.fy
    if not all(map(isfinite, (x, y, z))):
        raise Rejected('invalid_position')
    return Observation((x, y, z), pnp_z, rms, fraction, mad)
