"""Search position and heading jointly for the last approach to a mapped post."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import numpy as np

from corridor_study import choice, paths, surface

# The planning target is the recorded nominal coordinate. The marker used
# for physical scoring and terminal images has independent position error.
STANDOFF = 1.29
SAMPLES = paths.SAMPLES


def mapped(route):
    return np.array([route.length + STANDOFF, route.offset])


@lru_cache(maxsize=4)
def lattice(aim=None):
    """Position on a post-centered arc, stand-off, and three lateral offsets."""
    angle = np.array(
        [0.0, 0.14, -0.14, 0.28, -0.28, 0.42, -0.42, 0.56, -0.56, 0.70, -0.70]
    )
    gap = np.array(
        [STANDOFF, 1.19, 1.36] if aim is None else [aim, aim + 0.025, aim - 0.025]
    )
    axis = np.array([0.0, 0.15, -0.15, 0.30, -0.30, 0.45, -0.45, 0.60, -0.60])
    a = np.stack(np.meshgrid(angle, gap, axis, axis, axis, indexing="ij"), axis=-1)
    skip = len(axis) ** 3 if aim is None else 0
    result = a.reshape(-1, 5)[skip:].copy()
    result.flags.writeable = False
    return result


def curves(route, params, *, stride=1):
    """Zero initial slope and known heading at every adjusted end position."""
    if (
        params.ndim != 2
        or params.shape[1] != 5
        or not 1 <= len(params) <= 30000
        or not np.isfinite(params).all()
        or np.max(abs(params[:, 0])) > 0.75
        or np.min(params[:, 1]) < 1.15
        or np.max(params[:, 1]) > 1.39
        or np.max(abs(params[:, 2:])) > 0.85
        or type(stride) is not int
        or stride < 1
        or (SAMPLES - 1) % stride
    ):
        raise ValueError("terminal candidates")
    angle, radius = params[:, 0:1], params[:, 1:2]
    shifts = params[:, 2:]
    east, north = mapped(route)
    length = east - radius * np.cos(angle)
    line = north - radius * np.sin(angle)
    tangent = length * np.tan(angle)
    u, values, slopes = (a[::stride] for a in paths.basis())
    q = np.pi * u
    y = (
        0.5 * (1 - np.cos(q)) * line
        + route.bow * np.sin(q) ** 2
        + (u**3 - u**2) * tangent
        + shifts @ values.T
    )
    dy = (
        np.pi * (0.5 * np.sin(q) * line + route.bow * np.sin(2 * q))
        + (3 * u * u - 2 * u) * tangent
        + shifts @ slopes.T
    )
    theta = np.arctan(dy / length)
    theta[:, 0] = 0.0
    theta[:, -1] = angle[:, 0]
    y[:, 0] = 0.0
    y[:, -1] = line[:, 0]
    path = np.stack([length * u, y, theta], axis=2)
    steps = np.diff(path, axis=1)
    movement = np.hypot(steps[:, :, 0], steps[:, :, 1])
    turning = abs(steps[:, :, 2])
    return paths.Geometry(
        shifts, path, movement + paths.EFFECTIVE_HALF_TRACK * turning, turning.sum(1)
    )


def post_margin(route, path):
    """Minimum nominal distance of an expanded planar body to the mapped post."""
    post = mapped(route)
    dx, dy = np.moveaxis(post[None, None, :] - path[:, :, :2], 2, 0)
    yaw = path[:, :, 2]
    c = np.cos(yaw)
    s = np.sin(yaw)
    x = c * dx + s * dy
    y = c * dy - s * dx
    # Include both tire alternatives. Uncertainty is budgeted separately.
    f = np.maximum(x - 0.62, -0.64 - x)
    lateral = abs(y) - 0.62
    outside = np.hypot(np.maximum(f, 0), np.maximum(lateral, 0))
    return np.min(outside + np.minimum(np.maximum(f, lateral), 0.0), axis=1)


@dataclass(frozen=True)
class Options:
    poses: np.ndarray  # the complete five search parameters per row
    expense: np.ndarray
    demand: np.ndarray
    support: np.ndarray
    gap: np.ndarray
    post: np.ndarray

    def valid(self, cfg):
        return (
            (self.support >= cfg.min_support)
            & (self.gap >= cfg.reserve)
            & (self.post >= 0.51)
        )


def combine(groups):
    if not groups:
        z = np.empty(0)
        return Options(np.empty((0, 5)), z, z, z, z, z)
    return Options(
        *(
            np.concatenate([getattr(g, key) for g in groups])
            for key in Options.__annotations__
        )
    )


def assess(route, seen, origin, params, cfg, aim=None):
    if not len(params):
        return combine([])
    if aim is not None:
        params = params[np.abs(params[:, 1] - aim) <= 0.036]
        if not len(params):
            return combine([])
    budget = (paths.MOVING - cfg.taper) * paths.DT * cfg.speed
    low = curves(route, params, stride=8)
    params = params[low.demand <= budget + 1e-9]
    rows = []
    for first in range(0, len(params), 256):
        subset = params[first : first + 256]
        full = curves(route, subset)
        ids = full.demand <= budget
        if not ids.any():
            continue
        path = full.path[ids]
        post = post_margin(route, path)
        area = surface.sweep(seen, path, origin, tire=cfg.tire, native=cfg.native)
        gap = area.clearance()
        demand = full.demand[ids]
        values = subset[ids]
        dev = abs(values[:, 2:]).max(1)
        score = (
            demand
            + cfg.deviation * dev
            + cfg.missing * (1 - area.exposure)
            + 2.5 * area.pressure
            - cfg.reward * np.minimum(gap, 0.16)
            + 0.22 * abs(values[:, 0])
            + (
                0.6 * abs(values[:, 1] - STANDOFF)
                if aim is None
                else 3.5 * abs(values[:, 1] - aim)
            )
        )
        rows.append(Options(values, score, demand, area.exposure, gap, post))
    return combine(rows)


def polish(rows, cfg, level):
    """Half steps around good, feasible or almost feasible candidates."""
    miss = (
        np.maximum(cfg.reserve - rows.gap, 0.0)
        + np.maximum(0.51 - rows.post, 0.0)
        + 0.25 * np.maximum(cfg.min_support - rows.support, 0.0)
    )
    ids = np.unique(
        np.r_[
            np.argsort(rows.expense + 45 * miss, kind="stable")[:5],
            np.argsort(rows.expense + 230 * miss, kind="stable")[:5],
        ]
    )
    shifts = np.indices((3, 3, 3)).reshape(3, -1).T - 1
    delta = np.r_[
        np.column_stack([np.zeros((len(shifts), 2)), shifts]),
        np.c_[
            np.array(
                [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, -1], [-1, 1]]
            ),
            np.zeros((8, 3)),
        ],
    ]
    scale = np.array([0.14, 0.08, 0.15, 0.15, 0.15]) / 2**level
    values = (rows.poses[ids, None] + delta * scale).reshape(-1, 5)
    valid = (
        (abs(values[:, 0]) <= 0.75)
        & (values[:, 1] >= 1.15)
        & (values[:, 1] <= 1.39)
        & (abs(values[:, 2:]).max(1) <= 0.85)
    )
    all_rows = np.r_[rows.poses, values[valid]]
    _, keep = np.unique(
        np.rint(all_rows * 10000).astype(int), axis=0, return_index=True
    )
    return all_rows[np.sort(keep[keep >= len(rows.poses)])]


@dataclass(frozen=True)
class Approach(choice.Proposal):
    terminal: tuple[float, float]

    @property
    def changed(self):
        return True


def search(route, origin, seen, cfg, nominal_gap, *, aim=None):
    rows = assess(route, seen, origin, lattice(aim), cfg, aim)
    for level in range(1, cfg.levels + 1):
        candidates = polish(rows, cfg, level)
        if not len(candidates):
            break
        rows = combine([rows, assess(route, seen, origin, candidates, cfg, aim)])
    valid = rows.valid(cfg)
    if not valid.any():
        return None
    k = int(np.where(valid, rows.expense, np.inf).argmin())
    result = curves(route, rows.poses[k : k + 1])
    return Approach(
        paths.schedule(result, 0, taper=cfg.taper),
        "",
        int(valid.sum()),
        len(valid),
        nominal_gap,
        float(rows.gap[k]),
        float(rows.support[k]),
        float(rows.demand[k]),
        tuple(map(float, rows.poses[k, 2:])),
        int(seen.raised.sum()),
        tuple(map(float, rows.poses[k, :2])),
    )


@dataclass(frozen=True)
class Region:
    """Fallback only, or search a wider margin around a near-grazing path."""

    widen: float = 0.0

    def __post_init__(self):
        if not 0 <= self.widen <= 0.20:
            raise ValueError("search reserve")

    def __call__(self, route, origin, mapping, cfg):
        fixed = choice.resolve(
            "detour", route, origin, mapping.preview, cfg, contour=mapping.contour
        )
        if mapping.preview.reason or (
            not fixed.held and fixed.chosen_gap >= self.widen
        ):
            return fixed
        seen = surface.survey(
            mapping.preview, height=cfg.threshold, contour=mapping.contour
        )
        if seen.reason:
            return fixed
        selected = search(route, origin, seen, cfg, fixed.original_gap)
        if selected is None:
            return fixed
        if not fixed.held and selected.chosen_gap <= fixed.chosen_gap + 0.015:
            return fixed
        return replace(
            selected,
            eligible=selected.eligible + fixed.eligible,
            candidates=selected.candidates + fixed.candidates,
        )
