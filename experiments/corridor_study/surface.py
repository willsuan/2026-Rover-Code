"""Estimate high-ground extent from a local height preview, retaining unknowns."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from rover_dynamics.snapshot import read, WHEEL_BODIES
from terrain_forecast.preview import Preview, SHAPE, RES, X_MIN, index

MARGIN_CELLS = 48


@dataclass(frozen=True)
class Survey:
    raised: np.ndarray
    distance: np.ndarray
    support: np.ndarray
    reason: str


def survey(preview: Preview, *, height=0.082, minimum=4, contour=None):
    """Two levels distinguish supported ledges from isolated high returns."""
    import cv2

    f = preview.field
    if (
        f.shape != SHAPE
        or not np.isfinite(f).all()
        or f.dtype != np.float32
        or f[1].min() < 0
        or f[1].max() > 1
        or not 0.04 <= height <= 0.18
        or type(minimum) is not int
        or not 2 <= minimum <= 9
    ):
        raise ValueError("terrain preview")
    z, w = f
    measured = w >= 0.30
    above = (z >= height) & measured
    count = cv2.boxFilter(
        above.astype("f4"), -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT
    )
    seed = above & (count >= minimum)
    near = cv2.dilate(seed.astype("u1"), np.ones((3, 3), "u1")) > 0
    raised = seed | (near & measured & (z >= height * 0.72))
    if contour is not None:
        if (
            not isinstance(contour, np.ndarray)
            or contour.shape != measured.shape
            or contour.dtype != np.bool_
        ):
            raise ValueError("elevation contour")
        # The contour may infer extent beyond a visible ledge. It cannot
        # create a single additional observed ray for the coverage test.
        raised = contour.copy()
    valid = measured.astype("f4")
    support = cv2.boxFilter(
        valid, -1, (3, 3), normalize=True, borderType=cv2.BORDER_CONSTANT
    )
    empty = np.pad(~raised, MARGIN_CELLS, constant_values=True).astype("u1")
    if raised.any():
        distance = (
            cv2.distanceTransform(empty, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * RES
        )
    else:
        distance = np.full(empty.shape, 5.0, "f4")
    reason = str(preview.reason)
    if not reason and measured.sum() < 100:
        reason = "insufficient_forward_support"
    return Survey(raised, distance, support, reason)


@lru_cache(maxsize=1)
def chassis():
    """Nominal suspension ends and hub projections at neutral articulation."""
    links = read()["links"]

    def position(name):
        info = links[name]
        if "parent" not in info:
            return np.zeros(3)
        return position(info["parent"]) + np.asarray(info["xyz"])

    hubs = np.asarray([position(w)[:2] for w in WHEEL_BODIES])
    ends = hubs.copy()
    for i, name in enumerate(WHEEL_BODIES):
        ends[i, 1] = position(links[name]["parent"])[1]
    points = np.r_[ends, hubs]
    points.flags.writeable = False
    return points


def camera_frame(path, measured):
    if (
        path.ndim != 3
        or path.shape[-1] != 3
        or measured.shape != (3,)
        or not np.isfinite(path).all()
        or not np.isfinite(measured).all()
    ):
        raise ValueError("approach pose")
    x, y, yaw = np.moveaxis(path - measured, -1, 0)
    c, s = np.cos(measured[2]), np.sin(measured[2])
    return np.stack((c * x + s * y, c * y - s * x, yaw), axis=2)


@dataclass(frozen=True)
class Swept:
    link: np.ndarray  # nearest observed raised cell center across six links
    tire: np.ndarray  # nearest observed raised cell center across six tires
    exposure: np.ndarray  # fraction of local path samples with support
    pressure: np.ndarray  # mean quadratic proximity cost over all points

    radius: float = 0.045

    def clearance(self):
        # Nominal capsule radius and half tire width. The residual reserve
        # also needs to cover discretization, registration and tracking error.
        return np.minimum(self.link - 0.025, self.tire - self.radius)


def footprint(paths, measured):
    """Coordinates of each nominal low mechanism point along the curves."""
    body = camera_frame(paths, measured)
    x, y, yaw = [a[..., None] for a in np.moveaxis(body, -1, 0)]
    c, s = np.cos(yaw), np.sin(yaw)
    u, v = chassis().T
    return x + c * u - s * v, y + s * u + c * v


def sweep(surface, path, measured, *, tire="hub", native=False):
    """Measure proximity to the observed features, never extrapolating support."""
    import cv2

    if tire not in ("hub", "tread", "round", "mixed"):
        raise ValueError("wheel footprint")
    radius = {"hub": 0.045, "tread": 0.045, "mixed": 0.072, "round": 0.14}[tire]
    if native:
        import _corridor_sweep

        pose = camera_frame(path, measured)
        axes = np.empty((*pose.shape[:2], 4), dtype=np.float64)
        axes[:, :, :2] = pose[:, :, :2]
        axes[:, :, 2] = np.cos(pose[:, :, 2])
        axes[:, :, 3] = np.sin(pose[:, :, 2])
        result = _corridor_sweep.sweep(
            axes,
            chassis(),
            surface.distance,
            surface.support,
            tire in ("tread", "mixed"),
        )
        return Swept(*result, radius)
    x, y = footprint(path, measured)
    col, row = index(x, y)

    def sample(raster, pad=0, fill=0.0, coords=(col, row)):
        col, row = coords
        # One row per candidate and a flattened station-by-component dimension.
        u = (col.reshape(len(x), -1) + pad).astype("f4")
        v = (row.reshape(len(x), -1) + pad).astype("f4")
        return cv2.remap(
            raster,
            u,
            v,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=fill,
        ).reshape(col.shape)

    distance = sample(surface.distance, MARGIN_CELLS)
    observed = sample(surface.support)
    band = (x >= max(0.82, X_MIN)) & (x <= 2.62)
    rich = observed >= 0.22
    total = np.maximum(1, band.sum((1, 2)))
    coverage = (rich & band).sum((1, 2)) / total
    if tire in ("tread", "mixed"):
        # Additional stations near the leading and trailing edges of each
        # tire. Retain the same coverage test for a matched comparison.
        yaw = path[:, :, 2] - measured[2]
        cs = np.cos(yaw)[..., None] * 0.115 / RES
        sn = np.sin(yaw)[..., None] * 0.115 / RES
        inner = distance[:, :, 6:]
        a, b = col[:, :, 6:], row[:, :, 6:]
        for direction in (-1, 1):
            edge = sample(
                surface.distance,
                MARGIN_CELLS,
                coords=(a + direction * cs, b + direction * sn),
            )
            np.minimum(inner, edge, out=inner)
    proximity = np.maximum(0.16 - distance, 0.0) / 0.16
    return Swept(
        distance[:, :, :6].min(axis=(1, 2)),
        distance[:, :, 6:].min(axis=(1, 2)),
        coverage,
        (proximity**2).mean((1, 2)),
        radius,
    )
