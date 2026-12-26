"""Infer one-sided support from positive peripheral depth measurements only."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from grip_depth.pair_review import geometry
from rover_replay.records import digest
from table_witness.measure import Change

NATIVE = 160
WIDE = 256
WIDTHS = (NATIVE, 192, 208, 224, WIDE)
PRIMARY = 224
BURST = 5
NORMALS = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]])
GROUP_MM = 20.0
REF_BAND_MM = 4.0
REF_GROUPS = 6
REF_SPAN_MM = 100.0
INTERIOR_PX = 4
STRIP_MM = 16.0
TOL_MM = 1.5
GROUPS = 3
TOP_MM = 7.0
ACTIVE_MM = 1.0


def image_ids():
    """Two 256-wide angular grids. The central 160 is always excluded."""
    pixels = np.arange(2 * WIDE**2, dtype=np.int32)
    return pixels[~inside(pixels, NATIVE)]


def uv(pixels):
    v, u = np.divmod(pixels, WIDE)
    return u, v % WIDE


def inside(pixels, width):
    lo = (WIDE - width) // 2
    hi = WIDE - lo
    u, v = uv(pixels)
    return (lo <= u) & (u < hi) & (lo <= v) & (v < hi)


def eye(pixels):
    return pixels // WIDE**2


def validate(pixels, width=WIDE):
    if (
        width not in WIDTHS
        or pixels.dtype.kind != "i"
        or pixels.ndim != 1
        or (pixels < 0).any()
        or (pixels >= 2 * WIDE**2).any()
        or np.any(pixels[1:] <= pixels[:-1])
        or inside(pixels, NATIVE).any()
        or not inside(pixels, width).all()
    ):
        raise ValueError("expected distinct ordered outer pixels")


def directions(camera, pixels):
    """Reported camera pose in the local table frame. Units are metres."""
    _, _, f, rig = geometry(camera)
    u, v = uv(pixels)
    mid = (WIDE - 1) / 2
    local = np.column_stack(((u - mid) / f, (v - mid) / f, np.ones(len(u))))
    return -rig.rotation.T @ rig.translation, local @ rig.rotation


def project(cameras, pixels):
    """Return plane coordinates in mm and expected axial depths in m."""
    validate(pixels)
    if len(cameras) != 2 or cameras[0]["sensor_id"] == cameras[1]["sensor_id"]:
        raise ValueError("expected two distinct camera views")
    xy = np.empty((len(pixels), 2))
    depth = np.empty(len(pixels))
    eyes = eye(pixels)
    for j, camera in enumerate(cameras):
        take = eyes == j
        origin, rays = directions(camera, pixels[take])
        if origin[2] <= 0 or np.any(rays[:, 2] >= 0):
            raise ValueError("ambiguous plane intersection")
        z = -origin[2] / rays[:, 2]
        depth[take] = z
        xy[take] = 1000 * (origin[:2] + z[:, None] * rays[:, :2])
    return xy, depth


def positive(depth, plane):
    """Two inliers and a strict majority of received samples must agree."""
    if (
        depth.shape != (BURST, len(plane))
        or depth.dtype.kind != "f"
        or np.isinf(depth).any()
        or np.any(depth <= 0)
    ):
        raise ValueError("invalid five-exposure depth packet")
    available = np.count_nonzero(np.isfinite(depth), axis=0)
    near = np.count_nonzero(np.abs(depth - plane) * 1000 <= TOP_MM, axis=0)
    return (near >= 2) & (2 * near > available)


def bins(tangent):
    return np.floor(tangent / GROUP_MM).astype(np.int32)


def limits(pixels, xy, eligible, width):
    """Fit outward-facing limits on an empty survey. No absence test."""
    in_frame = inside(pixels, width) & eligible
    interior = inside(pixels, width - 2 * INTERIOR_PX) & eligible
    result = []
    for axis, normal in enumerate(NORMALS):
        support = xy @ normal
        maximum = support[in_frame].max(initial=-np.inf)
        near = interior & (support >= maximum - REF_BAND_MM)
        tangent = xy[near, 1 - axis // 2]
        span = float(np.ptp(tangent)) if len(tangent) else 0.0
        count = len(np.unique(bins(tangent)))
        visible = count >= REF_GROUPS and span >= REF_SPAN_MM
        result.append(
            dict(
                limit_mm=float(maximum) if visible else None,
                groups=count,
                span_mm=span,
                inliers=len(tangent),
            )
        )
    return result


@dataclass(frozen=True)
class Strip:
    width: int
    pixels: np.ndarray
    xy: np.ndarray
    plane: np.ndarray
    side: np.ndarray
    limit: np.ndarray

    def spec(self):
        eyes = eye(self.pixels)
        return dict(
            width=self.width,
            extra_pixels_per_eye=self.width**2 - NATIVE**2,
            retained_per_eye=[int((eyes == i).sum()) for i in range(2)],
            pixels_sha256=digest(self.pixels.astype("<i4").tobytes()),
        )


def strip(pixels, xy, plane, ref, width):
    """Use the closest surveyed face once per ray, including near corners."""
    side_limit = np.asarray(
        [s["limit_mm"] if s["limit_mm"] is not None else np.inf for s in ref]
    )
    distance = np.abs(xy @ NORMALS.T - side_limit)
    side = np.argmin(distance, axis=1)
    keep = inside(pixels, width) & (distance.min(axis=1) <= STRIP_MM)
    ids = pixels[keep]
    validate(ids, width)
    return Strip(width, ids, xy[keep], plane[keep], side[keep], side_limit[side[keep]])


def calibrate(cameras, depth):
    pixels = image_ids()
    xy, plane = project(cameras, pixels)
    eligible = positive(depth, plane)
    references = {}
    for width in WIDTHS:
        ref = limits(pixels, xy, eligible, width)
        references[str(width)] = dict(
            sides=ref,
            **strip(pixels, xy, plane, ref, width).spec(),
        )
    return references


def plans(cameras, references):
    pixels = image_ids()
    xy, plane = project(cameras, pixels)
    result = {}
    for width in WIDTHS:
        expected = references[str(width)]
        current = strip(pixels, xy, plane, expected["sides"], width)
        if dict(sides=expected["sides"], **current.spec()) != expected:
            raise ValueError("different sparse survey")
        result[width] = current
    return result


def groups(side, tangent):
    # A side and 20 mm interval count once even when both eyes see them.
    return 4 * bins(tangent) + side


def support(xy, side, limit):
    normal = NORMALS[side]
    outward = np.einsum("ij,ij->i", xy, normal) - limit
    tangent = xy[np.arange(len(xy)), 1 - side // 2]
    ids = groups(side, tangent)
    outside = outward > TOL_MM
    near = (outward <= 0.0) & (outward >= -REF_BAND_MM)
    return dict(
        contradictions=int(outside.sum()),
        outside=len(np.unique(ids[outside])),
        near=len(np.unique(ids[near])),
    )


def diagnostic(plan, depth, change):
    """Observe only the proposed rigid pose and measured peripheral depths."""
    if not isinstance(change, Change):
        raise ValueError("expected a measured planar transform")
    mask = positive(depth, plan.plane)
    xy = plan.xy[mask]
    which = plan.side[mask]
    bound = plan.limit[mask]
    return dict(
        positive=int(mask.sum()),
        identity=support(xy, which, bound),
        candidate=support(change.apply(xy), which, bound),
    )


def policy(evidence, prior):
    """Five vetoes against an already accepted correction beyond the threshold."""
    raw = evidence["candidate"]["contradictions"] > 0
    conflict = evidence["candidate"]["outside"] >= GROUPS
    corroborated = (
        not conflict
        and evidence["candidate"]["near"] >= GROUPS
        and evidence["identity"]["outside"] >= GROUPS
    )
    combined = conflict or prior == "supports_identity"
    return dict(
        any_point=raw,
        grouped=conflict,
        strict=not corroborated,
        hybrid=combined,
        strict_hybrid=combined or not (corroborated or prior == "supports_correction"),
    )
