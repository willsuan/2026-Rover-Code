"""Joint corner and inverse-depth fit for one upright three-sided marker.

Uses a level, left-registered rectified camera with known stereo baseline.
Inputs contain at most two adjacent views of the same physical prism.
All decoded faces constrain one axis, yaw and height in the optical frame.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2 as cv
import numpy as np

from .post_observation import Camera, Rejected, _candidates, _refined
from .post_prism import _border_samples, _check_locations, _complement


@dataclass(frozen=True)
class Face:
    corners: np.ndarray
    normalized_x: np.ndarray
    inverse_m: np.ndarray
    side: float
    support: float


@dataclass(frozen=True)
class Estimate:
    optical_m: tuple[float, float, float]
    faces: int
    yaw_rad: float
    max_pixel_rms: float
    max_depth_residual_m: float
    max_plane_rms_m: float
    max_disparity_p90: float
    sigma_axis_m: float


CORNERS = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
CORNERS.flags.writeable = False


def decode(gray, marker):
    try:
        found, ids = _candidates(gray)
    except Rejected as exc:
        if str(exc) != "no_marker" or np.ptp(gray) < 25:
            raise
        found = _complement(gray, [], marker, resample=True)
        if not found:
            raise Rejected("no_marker")
        ids = [marker] * len(found)
    if len(ids) != len(found) or any(int(i) != marker for i in ids):
        raise Rejected("wrong_marker")
    found = list(found)
    # A second pass can reveal a conflicting ID or additional location
    # missed at the normal threshold window. Never drop an earlier decode.
    try:
        extra, other = _candidates(gray, 3)
    except Rejected as exc:
        if str(exc) != "no_marker":
            raise
    else:
        if any(int(i) != marker for i in other):
            raise Rejected("wrong_marker")
        used = set()
        for poly in extra:
            center = poly.reshape(4, 2).mean(0)
            matches = [
                i
                for i, c in enumerate(found)
                if np.linalg.norm(c.reshape(4, 2).mean(0) - center) < 3.0
            ]
            if not matches:
                found.append(poly)
                used.add(len(found) - 1)
            elif len(matches) != 1 or matches[0] in used:
                raise Rejected("ambiguous_match")
            else:
                used.add(matches[0])
    found.extend(_check_locations(gray, found, marker) or [])
    if len(found) not in (1, 2):
        raise Rejected("multiple_markers")
    # Use the more front-facing polygon to initialize the 3-D axis.
    return sorted(found, key=lambda q: -abs(cv.contourArea(q)))


def pixels(gray, polygon):
    raw = polygon.reshape(4, 2).copy()
    width = np.min(np.linalg.norm(np.roll(raw, -1, axis=0) - raw, axis=1))
    if width < 5.0 or not cv.isContourConvex(raw):
        raise Rejected("undersampled")
    # Preserve measured contrast for fitting. Amplification can saturate
    # white cells, moving subpixel edges towards the black square.
    corners = _refined(gray, polygon)[0] if width >= 12.0 else raw
    # A physically upright square may carry a quarter-turned code. The
    # largest rightward edge is the top edge for a visible vertical plane.
    edges = np.roll(corners, -1, axis=0) - corners
    index = int(np.argmax(edges[:, 0]))
    corners = np.roll(corners, -index, axis=0)
    if cv.contourArea(corners, oriented=True) <= 0.0:
        raise Rejected("face_order")
    if width >= 12.0:
        outer, _, inner = _border_samples(gray, corners)
        if np.any(np.median(outer - inner, axis=1) < 13):
            raise Rejected("border_disagreement")
    return corners, float(width)


def sample(gray, depth, k, polygon):
    corners, width = pixels(gray, polygon)
    H = cv.getPerspectiveTransform(CORNERS.astype("f4"), corners.astype("f4"))
    # Every interior pixel contributes. A sparse regular grid can alias
    # structured stereo corruption and systematically miss a bad column.
    inner = cv.perspectiveTransform((0.78 * CORNERS).astype("f4")[None], H)[0]
    x, y, w, h = cv.boundingRect(inner)
    if x < 0 or y < 0 or x + w > k.width or y + h > k.height or w * h > 1024 * 1024:
        raise Rejected("patch_outside")
    mask = np.zeros((h, w), np.uint8)
    cv.fillConvexPoly(mask, np.rint((inner - [x, y]) * 16).astype("i4"), 1, shift=4)
    v, u = np.nonzero(mask)
    if len(v) < 12:
        raise Rejected("undersampled")
    u += x
    v += y
    z = depth[v, u].astype(float)
    ok = np.isfinite(z) & (z > 0.18) & (z < 8.0)
    return Face(
        corners.astype(float),
        (u[ok] - k.cx) / k.fx,
        1.0 / z[ok],
        width,
        float(ok.mean()),
    )


def basis(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([s, 0.0, c]), np.array([c, 0.0, -s])


def initial(face, k, apothem, edge):
    """Robust inverse depth on the dominant face fixes the yaw branch."""
    u = face.normalized_x
    d = face.inverse_m
    if face.side < 12 or face.support < 0.55 or len(u) < 45:
        raise Rejected("sparse_depth")
    valid = np.ones(len(u), bool)
    for _ in range(3):
        a = u[valid]
        b = d[valid]
        center = a.mean()
        ss = (a - center) @ (a - center)
        if ss <= 1.0e-8:
            raise Rejected("plane_span")
        slope = (a - center) @ b / ss
        offset = b.mean() - slope * center
        residual = np.abs(slope * u + offset - d)
        valid = residual <= max(0.001, 4.0 * np.median(residual))
    # On an upright square, each vertical edge obeys h_px = fy * side / z.
    # Compare the two measured heights against disparity before combining
    # them in a joint fit, so a biased stereo pair cannot dominate both.
    left, right, lower_right, lower_left = face.corners
    mean_x = (face.corners[:, 0].mean() - k.cx) / k.fx
    observed = 0.5 * (lower_left[1] - left[1] + lower_right[1] - right[1])
    expected = k.fy * edge * (slope * mean_x + offset)
    if expected <= 0.0 or abs(observed / expected - 1.0) > 0.014:
        raise Rejected("scale_disagreement")
    phi = math.atan2(slope, offset)
    H = cv.getPerspectiveTransform(CORNERS.astype("f4"), face.corners.astype("f4"))
    if abs(H[2, 2]) < 1.0e-8:
        raise Rejected("face_center")
    x, y = H[:2, 2] / H[2, 2]
    ray = np.array([(x - k.cx) / k.fx, (y - k.cy) / k.fy, 1.0])
    rho = ray[0] * slope + offset
    if not 0.13 < rho < 5.0:
        raise Rejected("face_depth")
    return np.r_[ray / rho + apothem * basis(phi)[0], phi]


def offsets(faces):
    if len(faces) == 1:
        return (0.0,)
    # Facing inwards, the right-hand face has the more negative normal x.
    dx = faces[1].corners[:, 0].mean() - faces[0].corners[:, 0].mean()
    if abs(dx) < 6.0:
        raise Rejected("multiple_markers")
    return (0.0, -math.copysign(math.tau / 3.0, dx))


@dataclass(frozen=True)
class Residual:
    pixels: np.ndarray
    corner_jacobian: np.ndarray
    disparity: np.ndarray
    disparity_jacobian: np.ndarray
    incidence: float
    plane: np.ndarray


def linearize(state, face, angle, k, edge, apothem, fb):
    """Analytic derivatives in metric axis coordinates and face yaw."""
    center = state[:3]
    n, t = basis(state[3] + angle)
    a, b = CORNERS.T * (0.5 * edge)
    xyz = center - apothem * n + a[:, None] * t
    xyz[:, 1] += b
    plane = center @ n - apothem
    if np.min(xyz[:, 2]) < 0.15 or plane < 0.001:
        raise Rejected("face_visibility")
    incidence = plane / np.linalg.norm(center - apothem * n)
    xy = xyz[:, :2] / xyz[:, 2, None]
    f = np.array([k.fx, k.fy])
    pixel = xy * f + [k.cx, k.cy] - face.corners
    xyz_jac = np.zeros((4, 2, 3))
    xyz_jac[:, 0, 0] = xyz_jac[:, 1, 1] = 1.0
    xyz_jac[:, :, 2] = -xy
    xyz_jac *= f[None, :, None] / xyz[:, 2, None, None]
    dyaw = -apothem * t - a[:, None] * n
    corner_jac = np.empty((4, 2, 4))
    corner_jac[:, :, :3] = xyz_jac
    corner_jac[:, :, 3] = np.einsum("ijk,ik->ij", xyz_jac, dyaw)
    u = face.normalized_x
    dot = u * n[0] + n[2]
    pred = fb * dot / plane
    disparity = pred - fb * face.inverse_m
    range_jac = np.empty((len(u), 4))
    range_jac[:, :3] = -(pred / plane)[:, None] * n
    range_jac[:, 3] = (fb * (u * t[0] + t[2]) - pred * (center @ t)) / plane
    return Residual(
        pixel,
        corner_jac,
        disparity,
        range_jac,
        float(incidence),
        dot / face.inverse_m - plane,
    )


def equations(terms, faces):
    """Huber weighting, with a cap on effective independent depth samples."""
    A = np.zeros((4, 4))
    b = np.zeros(4)
    for term, face in zip(terms, faces, strict=True):
        z = len(term.disparity)
        for r, J, sigma, scale in (
            (
                term.pixels.ravel(),
                term.corner_jacobian.reshape(-1, 4),
                0.34 if face.side >= 12 else 0.95,
                1.0,
            ),
            (
                term.disparity,
                term.disparity_jacobian,
                0.16 + 0.25 * (1.0 - term.incidence),
                min(1.0, 32.0 / max(1, z)),
            ),
        ):
            w = (scale / sigma**2) * np.minimum(
                1.0, (2.5 * sigma) / np.maximum(abs(r), 1.0e-12)
            )
            weighted = J.T * w
            A += weighted @ J
            b += weighted @ r
    return A, b


def fit(faces, k, edge, side, baseline):
    apothem = side / (2.0 * math.sqrt(3))
    fb = k.fx * baseline
    angles = offsets(faces)
    state = initial(faces[0], k, apothem, edge)

    def evaluate():
        return [
            linearize(state, face, a, k, edge, apothem, fb)
            for face, a in zip(faces, angles, strict=True)
        ]

    for _ in range(9):
        terms = evaluate()
        A, b = equations(terms, faces)
        step = np.linalg.solve(A + 1.0e-8 * np.eye(4), b)
        if not np.isfinite(step).all():
            raise Rejected("solver")
        state -= step / max(1.0, abs(step[3]) / 0.4, np.linalg.norm(step[:3]) / 0.25)
        if np.linalg.norm(step) < 1.0e-7:
            break
    terms = evaluate()
    A, _ = equations(terms, faces)
    cov = np.linalg.inv(A)
    sigma = math.sqrt(max(0.0, np.linalg.eigvalsh(cov[:3, :3])[-1]))
    if not 0.0 < sigma < 0.05:
        raise Rejected("pose_uncertainty")
    pixel = depth = rms = p90 = 0.0
    for i, (term, face) in enumerate(zip(terms, faces, strict=True)):
        errors = np.linalg.norm(term.pixels, axis=1)
        small = face.side < 12.0
        if term.incidence < 0.035 or (not i and term.incidence < 0.31):
            raise Rejected("face_angle")
        px = float(np.sqrt(np.mean(errors**2)))
        if px > (1.35 if small else 0.92) or errors.max() > (2.45 if small else 1.95):
            raise Rejected("reprojection")
        pixel = max(pixel, px)
        # A very oblique second face can be monocular. Its corners must
        # still reproject from the same fitted axis as the dominant face.
        if face.support < 0.55 or len(face.inverse_m) < 40:
            if i == 1 and term.incidence < 0.31 and face.support < 0.12:
                continue
            raise Rejected("sparse_depth")
        err = np.abs(term.disparity)
        med, q = np.quantile(err, [0.50, 0.90])
        if med > 0.31 + 0.38 * (1.0 - term.incidence) or q > 0.60 + 1.15 * (
            1.0 - term.incidence
        ):
            raise Rejected("disparity_fit")
        p90 = max(p90, float(q))
        plane = term.plane
        depth = max(depth, float(abs(np.median(plane))))
        good = err <= q
        rms = max(rms, float(np.sqrt(np.mean(plane[good] ** 2))))
    return Estimate(
        tuple(map(float, state[:3])),
        len(faces),
        float(state[3]),
        pixel,
        depth,
        rms,
        p90,
        sigma,
    )


def observe(
    gray, depth, k: Camera, marker_id, edge_m=0.15, face_m=0.2, *, baseline=0.12
):
    if (
        type(marker_id) is not int
        or not 0 <= marker_id < 50
        or not all(
            type(v) in (int, float) and math.isfinite(v)
            for v in (edge_m, face_m, baseline)
        )
        or not 0 < edge_m < face_m
        or not 0.04 <= baseline <= 0.35
    ):
        raise ValueError("marker geometry")
    if gray.shape != (k.height, k.width) or gray.dtype != np.uint8:
        raise Rejected("image_format")
    if depth.shape != gray.shape or depth.dtype not in (np.float32, np.float64):
        raise Rejected("depth_format")
    try:
        faces = [sample(gray, depth, k, poly) for poly in decode(gray, marker_id)]
        return fit(faces, k, edge_m, face_m, baseline)
    except (cv.error, np.linalg.LinAlgError, FloatingPointError) as exc:
        raise Rejected("vision_error") from exc
