"""Registered-depth baseline. The fitting code has no renderer or label access."""

from __future__ import annotations

from dataclasses import dataclass

import cv2 as cv
import numpy as np

STEP = 0.004
SIZE = 160
U, V = np.meshgrid(np.arange(SIZE) - 79.5, np.arange(SIZE) - 79.5)
D = np.stack([U, V, np.ones_like(U)], axis=2).astype(float)
ROWS, COLS = np.indices((96, 80))
X = (COLS - 39.5) * STEP
Y = (90 - ROWS) * STEP


@dataclass(frozen=True)
class Candidate:
    patch: np.ndarray
    pixel: tuple[int, int] | None
    point_m: tuple[float, float, float] | None
    direction: tuple[float, float, float] | None
    score: float
    quality: str


def rejected(reason):
    return Candidate(np.zeros((4, 96, 80), np.uint8), None, None, None, 0.0, reason)


def plane(z, f):
    """Trimmed inverse-depth least squares using sparse distributed samples."""
    vals = z[::3, ::3].reshape(-1)
    mask = np.isfinite(vals) & (vals > 0.2) & (vals < 3.0)
    if np.count_nonzero(mask) < 1200:
        raise ValueError("sparse_plane")
    a = D[::3, ::3].reshape(-1, 3)[mask]
    b = 1.0 / vals[mask]
    fit = np.ones(len(a), bool)
    for _ in range(3):
        coeff, _, rank, _ = np.linalg.lstsq(a[fit], b[fit], rcond=None)
        if rank != 3:
            raise ValueError("degenerate_plane")
        error = b - np.einsum("ij,j->i", a, coeff)
        median = np.median(error)
        mad = np.median(np.abs(error - median))
        fit = np.abs(error - median) < max(0.006, 2.8 * 1.4826 * mad)
    n = coeff * np.array([f, f, 1.0])
    height = 1.0 / np.linalg.norm(n)
    n *= height
    if n[2] < 0.42 or not 0.2 < height < 1.3 or fit.mean() < 0.50 or mad > 0.04:
        raise ValueError("plane_uncertainty")
    e1 = np.array([1.0, 0.0, 0.0]) - n[0] * n
    e1 /= np.linalg.norm(e1)
    return n, height, e1, np.cross(n, e1)


def _basis(mask):
    """Estimate the shaft in a metric overhead view, robust to a transverse head."""
    count, ids, stats, _ = cv.connectedComponentsWithStats(mask)
    if count < 2:
        raise ValueError("empty")
    component = 1 + int(np.argmax(stats[1:, 4]))
    if stats[component, 4] < 135:
        raise ValueError("small")
    y, x = np.nonzero(ids == component)
    p = (np.column_stack([x, y]) - 79.5) * STEP
    center = p.mean(axis=0)
    eig, axes = np.linalg.eigh(np.einsum("ki,kj->ij", p - center, p - center) / len(p))
    if eig[1] < 0.0017:
        raise ValueError("short")
    axis = axes[:, 1]
    for k in range(3):
        along = np.einsum("ij,j->i", p, axis)
        start, end = np.quantile(along, [0.019, 0.981])
        if not 0.16 < end - start < 0.46:
            raise ValueError("length")
        side = np.array([-axis[1], axis[0]])
        across = np.einsum("ij,j->i", p, side)
        if k == 0:

            def extent(values):
                return np.percentile(values, 92) - np.percentile(values, 8)

            if extent(across[along < start + 0.071]) > extent(
                across[along > end - 0.071]
            ):
                axis = -axis
                continue
        # Head at high coordinate. Fit a central line through the other end.
        bins = np.linspace(start + 0.011, start + 0.194, 11)
        mids = []
        for lo, hi in zip(bins, bins[1:]):
            band = (along >= lo) & (along < hi)
            if band.sum() >= 5:
                mids.append(np.median(p[band], axis=0))
        if len(mids) < 5:
            raise ValueError("shaft")
        pts = np.asarray(mids)
        line = cv.fitLine(
            pts.astype(np.float32), cv.DIST_HUBER, 0, 0.001, 0.001
        ).reshape(-1)
        nxt = line[:2].astype(float)
        axis = nxt if nxt @ axis > 0 else -nxt
    side = np.array([-axis[1], axis[0]])
    across = np.einsum("ij,j->i", p, side)
    along = np.einsum("ij,j->i", p, axis)
    offset = np.median(np.einsum("ij,j->i", pts, side))
    central = along[np.abs(across - offset) < 0.019]
    if len(central) < 30:
        raise ValueError("centerline")
    tail = np.quantile(central, 0.025) - 0.005
    return axis, side, axis * tail + side * offset


def _template():
    image = np.zeros(X.shape, np.float32)
    # Nominal grip, stem and pick silhouette in the canonical plane.
    image[(np.abs(X) < 0.015) & (Y > 0.002) & (Y < 0.205)] = 1.0
    image[(np.abs(X) < 0.009) & (Y > 0.17) & (Y < 0.31)] = 1.0
    poly = [
        (-0.072, 0.285),
        (0.027, 0.285),
        (0.10, 0.258),
        (0.047, 0.32),
        (-0.072, 0.333),
    ]
    pixels = np.rint([(39.5 + x / STEP, 90 - y / STEP) for x, y in poly]).astype(
        np.int32
    )
    cv.fillPoly(image, [pixels], 1.0)
    return image


TEMPLATE = _template()


def match(height):
    """Require head agreement independently of the shared handle shape."""
    head = cv.GaussianBlur((height[:36, :] > 0.015).astype(np.float32), (3, 3), 0.8)
    padded = cv.copyMakeBorder(head, 5, 5, 4, 4, cv.BORDER_CONSTANT)
    return float(np.max(cv.matchTemplate(padded, TEMPLATE[:36], cv.TM_CCORR_NORMED)))


def propose(view):
    z = view.depth
    f = view.focal
    if (
        z.shape != (SIZE, SIZE)
        or z.dtype != np.float32
        or view.rgb.shape != (SIZE, SIZE, 3)
        or view.rgb.dtype != np.uint8
        or not 100 <= f <= 300
    ):
        raise ValueError("unsupported crop or camera calibration")
    try:
        normal, h, e1, e2 = plane(z, f)
        valid = np.isfinite(z) & (z > 0.2) & (z < 3.0)
        height = h - np.where(valid, z, 0.0) * (
            (U * normal[0] + V * normal[1]) / f + normal[2]
        )
        height[~valid] = 0.0
        raised = (height > 0.013) & (height < 0.058)
        if raised.sum() < 64:
            return rejected("empty")
        # Splat measured points into the ground frame. Calibrated camera
        # intrinsics only, without access to simulated pose or boundaries.
        origin = np.array([0.0, 0.0, h / normal[2]])
        pts = D[raised] * np.array([1 / f, 1 / f, 1]) * z[raised, None] - origin
        rotate = np.stack([e1, e2])
        xy = np.rint(np.einsum("ij,kj->ik", pts, rotate) / STEP + 79.5).astype(int)
        xy = xy[(xy.min(axis=1) >= 0) & (xy.max(axis=1) < SIZE)]
        mask = np.zeros_like(z, np.uint8)
        mask[xy[:, 1], xy[:, 0]] = 1
        mask = cv.morphologyEx(
            mask, cv.MORPH_CLOSE, np.ones((4, 4), np.uint8), anchor=(1, 1)
        )
        # Even-sized kernels shift by one pixel during close. Restore centering.
        mask = np.roll(mask, (1, 1), axis=(0, 1))
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
        axis, side, tail = _basis(mask)
        a, b = axis @ rotate, side @ rotate
        ref = origin + tail @ rotate - 0.032 * normal
        return projected(view, a, b, ref, height, valid)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return rejected(str(exc))


def projected(view, a, b, ref, height, valid):
    """Measure a canonical head crop and retain a directly observed grip pixel."""
    z, f = view.depth, view.focal
    # Map a canonical top surface back into *observed* pixels.
    d = ref[2] + a[2] * Y + b[2] * X
    px = (79.5 + f * (ref[0] + a[0] * Y + b[0] * X) / d).astype(np.float32)
    py = (79.5 + f * (ref[1] + a[1] * Y + b[1] * X) / d).astype(np.float32)

    def warp(array):
        return cv.remap(array, px, py, cv.INTER_LINEAR)

    support = warp(valid.astype(np.float32))
    hm = warp(height.astype(np.float32)) / np.maximum(0.3, support)
    gray = cv.cvtColor(view.rgb, cv.COLOR_RGB2GRAY).astype(np.float32)
    contrast = np.clip(
        0.5 + (gray - cv.GaussianBlur(gray, (9, 9), 2.5)) / 135.0, 0.0, 1.0
    )
    patch = np.stack(
        [
            np.clip(hm / 0.060, 0.0, 1.0),
            warp(contrast),
            support,
            cv.GaussianBlur((hm > 0.014).astype(np.float32), (3, 3), 0.8),
        ]
    )
    patch = np.rint(255 * patch).astype(np.uint8)
    # Choose the closest visible central strip with coherent local height.
    best = None
    for row in (64, 67, 61, 70, 58, 73, 55):
        for col in (39, 40, 38, 41):
            x, y = int(round(float(px[row, col]))), int(round(float(py[row, col])))
            if (
                not 2 <= x < SIZE - 2
                or not 2 <= y < SIZE - 2
                or not 0.018 < height[y, x] < 0.046
            ):
                continue
            patch_z = height[y - 2 : y + 3, x - 2 : x + 3]
            good = float(np.mean((patch_z > 0.016) & (patch_z < 0.048)))
            quality = good - 0.021 * abs(row - 64) - 0.026 * abs(col - 39.5)
            if best is None or quality > best[0]:
                best = quality, x, y
    if best is None or best[0] < 0.33:
        return rejected("no_visible_grip")
    quality, x, y = best
    pos = D[y, x] * np.array([1 / f, 1 / f, 1]) * z[y, x]
    return Candidate(
        patch,
        (x, y),
        tuple(map(float, pos)),
        tuple(map(float, a)),
        match(hm) * min(1.0, quality / 0.7),
        "proposal",
    )
