"""Left-image inverse-depth memory for calibrated, rectified stereo."""

from __future__ import annotations

from dataclasses import dataclass
import cv2 as cv
import numpy as np

from stereo_odometry import motion, sparse
from stereo_quality.data import Images, Stereo
from stereo_quality.matcher import match


@dataclass(frozen=True)
class Depth:
    """d = focal length * baseline / axial distance in metres. Zero is unknown."""

    d: np.ndarray
    weight: np.ndarray

    def __post_init__(self):
        if (
            self.d.ndim != 2
            or self.d.shape != self.weight.shape
            or any(
                a.dtype != np.float32 or not np.isfinite(a).all() or np.any(a < 0)
                for a in (self.d, self.weight)
            )
            or np.any((self.d > 0) != (self.weight > 0))
        ):
            raise ValueError("inconsistent depth support")

    @property
    def valid(self):
        return self.weight > 0


@dataclass(frozen=True)
class Pose:
    current_from_previous: np.ndarray
    tracks: int
    inliers: int
    median_px: float


def grid(camera: Stereo):
    y, x = np.indices(camera.shape, dtype=np.float32)
    return x, y


def measure(pair: Images):
    """Reciprocal three-way semi-global matching, then local subpixel smoothing."""
    if pair.camera.offset_px != 0:
        raise ValueError("expected aligned horizontal principal points")
    raw = match(pair, cap=96)
    good = raw.valid & (raw.error <= 1.0) & (raw.disparity >= 0.75)
    good &= raw.disparity < min(pair.camera.span, 96) - 1.5
    d = np.where(good, raw.disparity, 0)
    w = np.where(good, 1 / (1 + raw.error**2), 0)
    support = cv.GaussianBlur(w, (5, 5), 1.15)
    local = cv.GaussianBlur(d * w, (5, 5), 1.15) / np.maximum(support, 1e-6)
    diff = np.abs(local - d)
    # Preserve an isolated return at depth boundaries instead of averaging layers.
    amount = np.clip((1.0 - diff) * 2, 0, 1)
    d = np.where(good, d + (local - d) * amount, 0)
    return Depth(d, w * (0.25 + 0.75 * support) / (1 + np.minimum(diff, 2)))


def locate(camera: Stereo, previous, current, depth: Depth):
    """Metric PnP on the old left depth and left-to-left tracks only."""
    p = sparse.corners(previous, 800)
    x, y = p.T.astype(int)
    p = p[(depth.weight[y, x] >= 0.2) & (depth.d[y, x] >= 2)]
    a, b, fb = sparse.track(previous, current, p)
    x, y = a.T.astype(int)
    tr = sparse.Tracks(a, b, depth.d[y, x], np.full(len(a), np.nan), fb)
    step = motion.initial(camera, tr)
    r = step[:3, :3]
    if (
        not np.isfinite(step).all()
        or np.linalg.norm(step[:3, 3]) > 1.5
        or np.trace(r) < 1 + 2 * np.cos(0.6)
    ):
        raise motion.Lost("step_bounds")
    xyz = motion.apply(step, motion.points(camera, tr))
    with np.errstate(divide="ignore", invalid="ignore"):
        err = np.linalg.norm(motion.project(camera, xyz) - b, axis=1)
    ok = (xyz[:, 2] > 0.25) & (err <= 2)
    bins = np.floor(a[ok] * [4 / camera.width, 3 / camera.height]).astype(int)
    if ok.sum() < max(12, len(tr) / 4) or len(np.unique(bins, axis=0)) < 3:
        raise motion.Lost("weak_left_tracks")
    return Pose(step, len(a), int(ok.sum()), float(np.median(err[ok])))


def project(camera, source, transform):
    """Transport weighted inverse depth through a rigid source-to-target transform."""
    if (
        source.d.shape != camera.shape
        or transform.shape != (4, 4)
        or not np.isfinite(transform).all()
        or not np.array_equal(transform[3], [0, 0, 0, 1])
        or not np.allclose(
            transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5
        )
        or np.linalg.det(transform[:3, :3]) < 0.9999
    ):
        raise ValueError("invalid depth transport")
    x, y = grid(camera)
    f = camera.f_px
    x -= camera.cx_px
    y -= camera.cy_px
    rho = source.d / (f * camera.baseline_m)
    r = transform[:3, :3].astype(np.float32)
    t = transform[:3, 3].astype(np.float32)

    def q(i):
        return r[i, 0] * x + r[i, 1] * y + f * (r[i, 2] + rho * t[i])

    scale = q(2) / f
    inv = np.divide(1, scale, where=scale > 0.15, out=np.zeros_like(scale))
    u = q(0) * inv + camera.cx_px
    v = q(1) * inv + camera.cy_px
    d = source.d * inv
    inside = (
        source.valid
        & (d > 0)
        & (u >= 0)
        & (v >= 0)
        & (u < camera.width - 1)
        & (v < camera.height - 1)
    )
    return splat(camera.shape, u[inside], v[inside], d[inside], source.weight[inside])


def splat(shape, u, v, d, w):
    """Bilinear z-buffer. Reject depth layers behind a supported foreground."""
    h, width = shape
    x = u.astype(np.int32)
    y = v.astype(np.int32)
    i = y * width + x
    a, b = u - x.astype(np.float32), v - y.astype(np.float32)
    idx = np.concatenate((i, i + 1, i + width, i + width + 1))
    area = np.concatenate(((1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b))
    inv = np.tile(d, 4)
    size = h * width
    nearest = np.zeros(size, dtype=np.float32)
    np.maximum.at(nearest, idx, np.where(area >= 0.04, inv, 0))
    use = (inv >= nearest[idx] - 1.5) & (nearest[idx] > 0)
    weight = area * np.tile(w, 4) * use

    def scatter(values):
        return np.bincount(idx, weights=values, minlength=size).astype(np.float32)

    den = scatter(weight)
    num = scatter(weight * inv)
    den[den < 0.03] = 0
    z = np.divide(num, den, where=den > 0, out=np.zeros_like(den))
    return Depth(z.reshape(shape), den.reshape(shape))


def fuse(new: Depth, prior: Depth):
    """Discount past geometry and reject inconsistent layers on fresh returns."""
    delta = np.abs(new.d - prior.d)
    history = 0.75 * np.minimum(prior.weight, 2)
    history *= np.where(new.valid, (delta < 1.5) / (1 + delta**2), 1)
    den = new.weight + history
    den[den < 0.05] = 0
    d = np.divide(
        new.weight * new.d + history * prior.d,
        den,
        out=np.zeros_like(den),
        where=den > 0,
    )
    return Depth(d, den)


def right_from_left(camera):
    view = np.eye(4)
    view[0, 3] = -camera.baseline_m
    return view


def transfer(camera, left, depth, fallback):
    """Use the current left observation on projected right-image rays."""
    x, y = grid(camera)
    u = x + depth.d
    supported = depth.valid & (u < camera.width - 1)
    value = cv.remap(left, u, y, cv.INTER_LINEAR)
    return np.where(supported, value, fallback), supported
