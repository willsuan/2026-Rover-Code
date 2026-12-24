"""Select a reference using only the requested route, measured pose and stereo."""

from __future__ import annotations
from dataclasses import dataclass

import numpy as np

from .paths import Scheduled, Route, MOVING, DT, geometry, schedule, attainable
from .surface import survey, sweep

POLICIES = ("original", "retimed", "veto", "detour")


@dataclass(frozen=True)
class Settings:
    threshold: float = 0.082
    reserve: float = 0.080
    min_support: float = 0.48
    speed: float = 0.86
    taper: int = 10
    deviation: float = 0.95
    missing: float = 1.2
    tire: str = "hub"
    levels: int = 0
    reward: float = 1.2
    check_first: bool = False
    native: bool = False

    def __post_init__(self):
        if (
            not 0.04 <= self.threshold <= 0.16
            or not 0.02 <= self.reserve <= 0.25
            or not 0.1 <= self.min_support <= 1.0
            or not 0.60 <= self.speed <= 0.95
            or type(self.taper) is not int
            or not 3 <= self.taper <= 18
            or not 0.0 <= self.deviation <= 5.0
            or not 0.0 <= self.missing <= 10.0
            or self.tire not in ("hub", "mixed", "round", "tread")
            or type(self.check_first) is not bool
            or type(self.native) is not bool
            or type(self.levels) is not int
            or not 0 <= self.levels <= 3
            or not 0.0 <= self.reward <= 24.0
        ):
            raise ValueError("invalid corridor settings")


@dataclass(frozen=True)
class Proposal:
    command: Scheduled | Route | None
    reason: str
    eligible: int
    candidates: int
    original_gap: float | None
    chosen_gap: float | None
    support: float | None
    demand: float | None
    knots: tuple[float, ...] | None
    raised: int

    @property
    def held(self):
        return self.command is None

    @property
    def changed(self):
        return bool(self.knots is not None and any(self.knots))


def resolve(name, route, measured, preview, cfg=Settings(), *, contour=None):
    if name not in POLICIES or not isinstance(route, Route):
        raise ValueError("route or policy")
    if name == "original":
        return Proposal(route, "", 1, 1, None, None, None, None, (0.0, 0.0, 0.0), 0)
    if name == "retimed":
        base = geometry(route, np.zeros((1, 3)))
        return Proposal(
            schedule(base, 0, taper=cfg.taper),
            "",
            1,
            1,
            None,
            None,
            None,
            float(base.demand[0]),
            (0.0, 0.0, 0.0),
            0,
        )
    seen = survey(preview, height=cfg.threshold, contour=contour)
    raised = int(seen.raised.sum())
    if seen.reason:
        return Proposal(None, seen.reason, 0, 0, None, None, None, None, None, raised)
    budget = DT * (MOVING - cfg.taper) * cfg.speed
    if name == "veto" or cfg.check_first:
        base = geometry(route, np.zeros((1, 3)))
        area = sweep(seen, base.path, measured, tire=cfg.tire, native=cfg.native)
        original = entries(base, np.array([0]), area, cfg)
        if name == "veto" or original.feasible(cfg, budget)[0]:
            return pick_route(route, original, cfg, budget, raised)
    curves = attainable(route, budget) if cfg.check_first else geometry(route)
    fits = curves.demand <= budget
    # Keep index zero for diagnosis regardless of wheel demand.
    fits[0] = True
    ids = np.flatnonzero(fits)
    area = sweep(seen, curves.path[ids], measured, tire=cfg.tire, native=cfg.native)
    rows = entries(curves, ids, area, cfg)
    if cfg.levels and not rows.feasible(cfg, budget)[0]:
        rows = refine(route, measured, cfg, seen, rows, budget)
    return pick_route(route, rows, cfg, budget, raised)


@dataclass(frozen=True)
class Pool:
    shifts: np.ndarray
    demand: np.ndarray
    gap: np.ndarray
    support: np.ndarray
    cost: np.ndarray

    def feasible(self, cfg, budget):
        return (
            (self.demand <= budget)
            & (self.support >= cfg.min_support)
            & (self.gap >= cfg.reserve)
        )


def entries(curves, ids, area, cfg):
    shifts = curves.controls[ids]
    gap = area.clearance()
    cost = (
        curves.demand[ids]
        + cfg.deviation * np.max(abs(shifts), axis=1)
        + cfg.missing * (1 - area.exposure)
        + 2.5 * area.pressure
        - cfg.reward * np.minimum(gap, 0.16)
    )
    return Pool(shifts, curves.demand[ids], gap, area.exposure, cost)


def neighbors(rows, cfg, budget, level):
    """Refine clearance and cost basins separately on a nested integer lattice."""
    excess = (
        np.maximum(cfg.reserve - rows.gap, 0.0)
        + 0.25 * np.maximum(cfg.min_support - rows.support, 0.0)
        + 0.15 * np.maximum(rows.demand - budget, 0.0)
    )
    # A fully blocked candidate can have the same zero minimum distance as
    # a near miss. Preserve diverse low-mismatch nominees as well as cheap ones.
    by_gap = np.argsort(excess + 0.004 * rows.cost, kind="stable")[:6]
    by_score = np.argsort(rows.cost + 50 * excess, kind="stable")[:6]
    chosen = np.unique(np.r_[by_gap, by_score])
    mm = np.rint(rows.shifts * 1000 * 4).astype(int)
    step = 360 >> level
    directions = np.indices((3, 3, 3)).reshape(3, -1).T - 1
    proposed = (mm[chosen, None] + step * directions).reshape(-1, 3)
    allowed = np.max(abs(proposed), axis=1) <= 2880
    stack = np.r_[mm, proposed[allowed]]
    _, ids = np.unique(stack, axis=0, return_index=True)
    return stack[np.sort(ids[ids >= len(mm)])] / 4000.0


def refine(route, measured, cfg, seen, rows, budget):
    for level in range(1, cfg.levels + 1):
        shifts = neighbors(rows, cfg, budget, level)
        if not len(shifts):
            break
        extra = geometry(route, shifts)
        ok = np.flatnonzero(extra.demand <= budget)
        if not len(ok):
            continue
        detail = sweep(seen, extra.path[ok], measured, tire=cfg.tire, native=cfg.native)
        more = entries(extra, ok, detail, cfg)
        rows = Pool(
            *(
                np.concatenate([getattr(rows, name), getattr(more, name)])
                for name in Pool.__annotations__
            )
        )
    return rows


def pick_route(route, rows, cfg, budget, raised):
    usable = rows.feasible(cfg, budget)
    n = int(usable.sum())
    original = float(rows.gap[0])
    if not n:
        reason = "no_clear_option"
        if not (rows.demand <= budget).any():
            reason = "wheel_demand"
        elif not ((rows.support >= cfg.min_support) & (rows.demand <= budget)).any():
            reason = "route_unobserved"
        return Proposal(
            None, reason, 0, len(rows.gap), original, None, None, None, None, raised
        )
    pick = 0 if usable[0] else int(np.where(usable, rows.cost, np.inf).argmin())
    command = (
        route
        if not pick
        else schedule(geometry(route, rows.shifts[pick : pick + 1]), 0, taper=cfg.taper)
    )
    return Proposal(
        command,
        "",
        n,
        len(rows.gap),
        original,
        float(rows.gap[pick]),
        float(rows.support[pick]),
        float(rows.demand[pick]),
        tuple(map(float, rows.shifts[pick])),
        raised,
    )
