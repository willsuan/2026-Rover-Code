"""Directional support for raised static features in a pair of depth histories.

The original image can include the tool and occlusions. The post-release cloud
is compared to that earlier map in one direction only. The input contract has no
object masks, command log, goal, simulator identity, or preferred correction.
"""

from __future__ import annotations

from dataclasses import dataclass
import cv2 as cv
import numpy as np
from grip_depth.pair_review import geometry
from table_witness.measure import Change


SCALES = (2.0, 4.0, 8.0)
CHANNELS = ("same", "cross")
VARIABLES = ("planar", "relief")
NAMES = tuple(
    f"{pair}_{kind}_{round(r)}mm"
    for pair in CHANNELS
    for kind in VARIABLES
    for r in SCALES
)
LIMIT = 1600
MIN_PIXELS = 3
IGNORE_MM = 1.0
SOURCE = (-205, 205, -75, 190)
EMPTY = np.empty((0, 3))


@dataclass(frozen=True)
class Cloud:
    points: np.ndarray
    sigma_mm: float | None
    frames: int
    reason: str

    def describe(self):
        return dict(
            pixels=len(self.points),
            sigma_mm=self.sigma_mm,
            frames=self.frames,
            reason=self.reason,
        )


def elevated(camera, stack):
    """Project supported elevations into the table frame, in millimetres."""
    _, _, focal, rig = geometry(camera)
    u = (np.arange(160) - 79.5) / focal
    x, y = np.meshgrid(u, u)
    ray = np.stack((x, y, np.ones_like(x)), axis=2) @ rig.rotation
    origin = -1000 * rig.rotation.T @ rig.translation
    if not 150 <= origin[2] <= 2000 or np.any(ray[..., 2] >= -0.1):
        raise ValueError("expected a downward-looking bench camera")

    plane = -origin[2] / ray[..., 2]
    # Disparity noise grows approximately quadratically with range. Estimate
    # its size on this observation rather than using a capture-style label.
    scale = abs(ray[..., 2]) * (plane / 600) ** 2
    total = np.zeros((160, 160), np.float64)
    count = np.zeros((160, 160), np.int16)
    sigmas = []
    for raw in stack:
        h = origin[2] + 1000 * raw * ray[..., 2]
        table = np.abs(h) < 60
        if table.sum() < 4096:
            continue
        h -= np.median(h[table])
        sigmas.append(1.4826 * np.median(np.abs(h[table]) / scale[table]))
        valid = np.isfinite(h)
        total[valid] += h[valid]
        count[valid] += 1
    if len(sigmas) < 3:
        return Cloud(EMPTY, None, len(sigmas), "missing_depth")

    sigma = max(1.0, float(np.median(sigmas)))
    h = total / np.maximum(count, 1)
    min_height = np.maximum(4.0, 2.8 * sigma * scale / np.sqrt(np.maximum(count, 1)))
    high = (count >= 2) & (h >= min_height) & (h <= 85)
    # An isolated very high sample cannot stand in for an observed feature.
    neighbors = cv.boxFilter(
        high.astype(np.uint8),
        -1,
        (3, 3),
        normalize=False,
        borderType=cv.BORDER_CONSTANT,
    )
    usable = high & (neighbors >= 3)
    dirs = ray[usable]
    z = (h[usable] - origin[2]) / dirs[:, 2]
    xyz = origin + dirs * z[:, None]
    a, b, c, d = SOURCE
    region = (xyz[:, 0] >= a) & (xyz[:, 0] <= b) & (xyz[:, 1] >= c) & (xyz[:, 1] <= d)
    points = xyz[region]
    if len(points) > LIMIT:
        return Cloud(EMPTY, sigma, len(sigmas), "crowded")
    return Cloud(
        points, sigma, len(sigmas), "ok" if len(points) >= MIN_PIXELS else "sparse"
    )


def clouds(cameras, depth, length):
    if (
        length not in (5, 9)
        or len(cameras) != 2
        or depth.dtype != np.float32
        or depth.shape != (2, length, 160, 160)
        or (depth <= 0).any()
        or (depth > 5).any()
    ):
        raise ValueError("invalid stationary depth capture")
    first, second = map(geometry, cameras)
    centers = [-r.rotation.T @ r.translation for r in (first[3], second[3])]
    if (
        first[0] == second[0]
        or first[1] == second[1]
        or np.linalg.norm(np.subtract(*centers)) < 0.05
    ):
        raise ValueError("duplicate camera")
    seen = set()
    for frame in depth.reshape(-1, 160, 160):
        if np.isnan(frame).all():
            continue
        key = np.nan_to_num(frame, nan=0).tobytes()
        if key in seen:
            raise ValueError("duplicate stationary exposure")
        seen.add(key)
    return tuple(elevated(c, d) for c, d in zip(cameras, depth, strict=True))


def agreement(before, after, change):
    """Smooth one-sided nearest-surface overlap at three physical scales."""
    moved = change.apply(after[:, :2])
    nearest = []
    for start in range(0, len(after), 64):
        ix = slice(start, start + 64)
        delta = moved[ix, None, :] - before[None, :, :2]
        squared = np.einsum("ijk,ijk->ij", delta, delta)
        z = after[ix, 2, None] - before[None, :, 2]
        nearest.append(
            np.stack((squared.min(1), (squared + 0.5 * z * z).min(1)), axis=1)
        )
    closest = np.concatenate(nearest, axis=0)
    return np.exp(-0.5 * closest[:, :, None] / np.square(SCALES)).mean(axis=0).ravel()


def signature(before, after, change):
    # Cross-eye matching reduces dependence on identical pixel grids.
    return np.concatenate(
        [
            0.5
            * (
                agreement(before[j].points, after[0].points, change)
                + agreement(before[1 - j].points, after[1].points, change)
            )
            for j in range(2)
        ]
    )


def describe(before, after, candidate):
    summary = dict(
        before=[p.describe() for p in before] if before else None,
        after=[p.describe() for p in after],
        correction_mm=candidate.distance(),
        identity=None,
        candidate=None,
    )
    if before is None:
        issue = "missing_history"
    else:
        issue = next((p.reason for p in (*before, *after) if p.reason != "ok"), None)
    if issue is not None:
        return dict(summary, reason=issue)
    summary.update(
        identity=signature(before, after, Change()).tolist(),
        candidate=signature(before, after, candidate).tolist(),
    )
    return dict(summary, reason="ok")
