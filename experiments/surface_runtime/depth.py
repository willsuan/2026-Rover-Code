"""Prepare source rays and evaluate the original static observation numerically."""

from __future__ import annotations

from dataclasses import dataclass
import cv2 as cv
import numpy as np

from static_witness import evidence as E

BLOCK = 64


def fixed(array):
    """Protect newly computed maps. Caller-owned measurements remain untouched."""
    array.setflags(write=False)
    return array


def pair(cameras):
    if len(cameras) != 2:
        raise ValueError("expected two camera calibrations")
    a, b = map(E.geometry, cameras)
    centers = [-r.rotation.T @ r.translation for r in (a[3], b[3])]
    if a[0] == b[0] or a[1] == b[1] or np.linalg.norm(np.subtract(*centers)) < 0.05:
        raise ValueError("duplicate camera")
    return (a, b)


def signature(eyes):
    # The receiving packet relabels each calibration by its content.
    return tuple(
        (name, f, rig.rotation.tobytes(), rig.translation.tobytes())
        for name, _, f, rig in eyes
    )


@dataclass(frozen=True)
class Rays:
    origin: np.ndarray
    ray: np.ndarray
    axial: np.ndarray
    scale: np.ndarray

    @classmethod
    def build(cls, eye):
        _, _, focal, rig = eye
        u = (np.arange(160) - 79.5) / focal
        x, y = np.meshgrid(u, u)
        ray = np.stack((x, y, np.ones_like(x)), axis=2) @ rig.rotation
        origin = -1000 * rig.rotation.T @ rig.translation
        if not 150 <= origin[2] <= 2000 or np.any(ray[..., 2] >= -0.1):
            raise ValueError("expected a downward-looking bench camera")
        axial = ray[..., 2].copy()
        plane = -origin[2] / axial
        scale = abs(axial) * (plane / 600) ** 2
        return cls(fixed(origin), fixed(ray), fixed(axial), fixed(scale))


def validate(depth, length):
    if (
        length not in (5, 9)
        or depth.dtype != np.float32
        or depth.shape != (2, length, 160, 160)
        or (depth <= 0).any()
        or (depth > 5).any()
    ):
        raise ValueError("invalid stationary depth capture")
    seen = set()
    for frame in depth.reshape(-1, 160, 160):
        missing = np.isnan(frame)
        if missing.all():
            continue
        # Zero cannot be a measured range. Normalize all NaN bit patterns.
        key = np.where(missing, np.float32(0), frame).tobytes()
        if key in seen:
            raise ValueError("duplicate stationary exposure")
        seen.add(key)


def elevated(grid, stack):
    total = np.zeros((160, 160), np.float64)
    count = np.zeros((160, 160), np.int16)
    sigmas = []
    for raw in stack:
        # Preserve the float32 conversion to millimetres before projecting.
        height = 1000 * raw * grid.axial
        height += grid.origin[2]
        keep = np.abs(height) < 60
        if np.count_nonzero(keep) < 4096:
            continue
        height -= np.median(height[keep], overwrite_input=True)
        deviations = (np.abs(height) / grid.scale)[keep]
        sigmas.append(1.4826 * np.median(deviations, overwrite_input=True))
        valid = np.isfinite(height)
        np.add(total, height, out=total, where=valid)
        count += valid
    if len(sigmas) < 3:
        return E.Cloud(E.EMPTY, None, len(sigmas), "missing_depth")
    sigma = max(1.0, float(np.median(sigmas)))
    denom = np.maximum(count, 1)
    h = total / denom
    threshold = np.maximum(4.0, 2.8 * sigma * grid.scale / np.sqrt(denom))
    high = (count >= 2) & (h >= threshold) & (h <= 85)
    neighbors = cv.boxFilter(
        high.astype(np.uint8),
        -1,
        (3, 3),
        normalize=False,
        borderType=cv.BORDER_CONSTANT,
    )
    usable = high & (neighbors >= 3)
    rays = grid.ray[usable]
    z = (h[usable] - grid.origin[2]) / rays[:, 2]
    xyz = grid.origin + rays * z[:, None]
    a, b, c, d = E.SOURCE
    region = (xyz[:, 0] >= a) & (xyz[:, 0] <= b) & (xyz[:, 1] >= c) & (xyz[:, 1] <= d)
    crop = E.build(fixed(xyz[region]), sigma, len(sigmas))
    if len(stack) == 5:
        skip = E.receiver_connected(usable, xyz)
        if (skip & region).any():
            return E.build(fixed(xyz[region & ~skip]), sigma, len(sigmas), crop)
    return crop


def clouds(grids, depth, length):
    validate(depth, length)
    return tuple(elevated(g, z) for g, z in zip(grids, depth, strict=True))


@dataclass(frozen=True)
class Source:
    """Pre-pickup measurement, indexed by its immutable source receipt."""

    receipt: str
    cameras: tuple
    grids: tuple[Rays, Rays]
    clouds: tuple[E.Cloud, E.Cloud]
    axes: tuple[np.ndarray, np.ndarray]

    @classmethod
    def prepare(cls, earlier, receipt):
        if earlier is None:
            if receipt is not None:
                raise ValueError("receipt without source history")
            return None
        if (
            not isinstance(receipt, str)
            or len(receipt) != 64
            or not set(receipt) <= set("0123456789abcdef")
        ):
            raise ValueError("missing source receipt")
        cameras, depth = earlier
        eyes = pair(cameras)
        grids = tuple(map(Rays.build, eyes))
        values = clouds(grids, depth, 9)
        axes = tuple(fixed(v.points.T.copy()) for v in values)
        return cls(receipt, signature(eyes), grids, values, axes)

    def current(self, cameras, depth, receipt):
        if receipt != self.receipt or signature(pair(cameras)) != self.cameras:
            raise ValueError("unmatched prepared source")
        return clouds(self.grids, depth, 5)


def agreement(axes, moved, heights):
    """Two exact nearest distances without an N × M × 2 temporary array."""
    nearest = np.empty((len(moved), 2))
    for start in range(0, len(moved), BLOCK):
        ix = slice(start, start + BLOCK)
        xy = moved[ix]
        x = xy[:, 0, None] - axes[0]
        y = xy[:, 1, None] - axes[1]
        np.square(x, out=x)
        np.square(y, out=y)
        x += y
        nearest[ix, 0] = x.min(axis=1)
        z = heights[ix, None] - axes[2]
        x += 0.5 * z * z
        nearest[ix, 1] = x.min(axis=1)
    return np.exp(-0.5 * nearest[:, :, None] / np.square(E.SCALES)).mean(axis=0).ravel()


def features(source, current, change):
    # Reuse each candidate's two projected clouds across same/cross comparisons.
    moved = [change.apply(v.points[:, :2]) for v in current]
    z = [v.points[:, 2] for v in current]
    return np.concatenate(
        [
            0.5
            * (
                agreement(source.axes[j], moved[0], z[0])
                + agreement(source.axes[1 - j], moved[1], z[1])
            )
            for j in (0, 1)
        ]
    )


def measure(source, current, candidate):
    if source is None:
        return E.measure(None, current, candidate)
    if any(v.reason != "ok" for v in (*source.clouds, *current)):
        return E.measure(source.clouds, current, candidate)
    return dict(
        before=[v.describe() for v in source.clouds],
        after=[v.describe() for v in current],
        correction_mm=candidate.distance(),
        reason="ok",
        identity=features(source, current, E.Change()).tolist(),
        candidate=features(source, current, candidate).tolist(),
    )


def stage(previous, cameras, depth, change, receipt):
    if isinstance(previous, Source) and previous.receipt != receipt:
        raise ValueError("unmatched prepared source")
    if previous is None and receipt is not None:
        raise ValueError("receipt without source history")
    if change.distance() <= E.IGNORE_MM:
        return dict(reason="small_correction", correction_mm=change.distance())
    prepared = (
        previous if isinstance(previous, Source) else Source.prepare(previous, receipt)
    )
    current = (
        prepared.current(cameras, depth, receipt)
        if prepared
        else clouds(tuple(map(Rays.build, pair(cameras))), depth, 5)
    )
    return measure(prepared, current, change)
