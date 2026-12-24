"""Select a reference using only the requested route, measured pose and stereo."""

from __future__ import annotations
from dataclasses import dataclass

import numpy as np

from .paths import Scheduled, Route, MOVING, DT, geometry, schedule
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
    curves = geometry(route, None if name == "detour" else np.zeros((1, 3)))
    # The first curve is the original shape. Measure its clearance even
    # when its required wheel travel does not fit the preferred timing.
    budget = DT * (MOVING - cfg.taper) * cfg.speed
    fits = curves.demand <= budget
    ids = np.flatnonzero(fits | (np.arange(len(fits)) == 0))
    area = sweep(seen, curves.path[ids], measured)
    clearance = area.clearance()
    visible = area.exposure >= cfg.min_support
    usable = (clearance >= cfg.reserve) & visible & fits[ids]
    count = int(usable.sum())
    gap = float(clearance[0])
    if not count:
        reason = "no_clear_option"
        if not fits[ids].any():
            reason = "wheel_demand"
        elif not np.any(visible & fits[ids]):
            reason = "route_unobserved"
        return Proposal(None, reason, 0, len(ids), gap, None, None, None, None, raised)
    if usable[0]:
        # Keep an already accepted original trajectory and speed law.
        return Proposal(
            route,
            "",
            count,
            len(ids),
            gap,
            gap,
            float(area.exposure[0]),
            float(curves.demand[0]),
            (0.0, 0.0, 0.0),
            raised,
        )
    offset = abs(curves.controls[ids]).max(1)
    score = (
        curves.demand[ids]
        + cfg.deviation * offset
        + cfg.missing * (1 - area.exposure)
        + 2.5 * area.pressure
        - 1.2 * np.minimum(clearance, 0.16)
    )
    k = int(np.where(usable, score, np.inf).argmin())
    i = int(ids[k])
    return Proposal(
        schedule(curves, i, taper=cfg.taper),
        "",
        count,
        len(ids),
        gap,
        float(clearance[k]),
        float(area.exposure[k]),
        float(curves.demand[i]),
        tuple(float(x) for x in curves.controls[i]),
        raised,
    )
