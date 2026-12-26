"""A bounded second search exclusively for unserved clearance refusals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from corridor_study import choice, paths, surface
from . import gate, geometry, planner


RETAIN = 0.020
TIRE_CREDIT = 0.100
OVERLAP_COST = 200.0


@dataclass(frozen=True)
class Decision:
    reason: str
    searched: int = 0
    geometry_pass: int = 0
    supported: int = 0
    strict: bool = False
    review: planner.Review | None = None


def adjusted(gaps, boxes):
    """Keep the true sampled gaps unmodified for the final veto and reporting."""
    result = gaps.copy()
    radius = geometry.body()[3]
    result[..., 1] += np.where(boxes[:, 4] <= radius, TIRE_CREDIT, 0.0)
    return result


def passes(gaps, boxes, allowance):
    margin = adjusted(gaps, boxes).min(axis=(-1, -2))
    return margin >= RETAIN + allowance


def strict(gaps, allowance):
    """Unmodified reserve on the exact same proposed path."""
    worst = float(gaps.min())
    return worst >= planner.CFG.reserve and worst > allowance


def merit(curves, ids, gaps, boxes, delta):
    target = np.clip(0.070 + 0.020 * (boxes[:, 0] - 1.0), 0.065, 0.095)
    costs, limits = planner.merit(curves, ids, adjusted(gaps, boxes), target, delta)
    overlap = np.maximum(0.0, -gaps[:, :, 1])
    return costs + OVERLAP_COST * (overlap**2).sum(axis=1), limits


def shortlist(route, origin, boxes, weights):
    """Use the original lattice with separate tire and shaft costs."""
    shifts = np.empty((0, 3))
    score = margin = np.empty(0)
    for level in range(4):
        if level == 0:
            curves = paths.attainable(route, planner.BUDGET)
        else:
            extra = planner.search_offsets(shifts, score, margin, level)
            if not len(extra):
                break
            curves = paths.geometry(route, extra)
        valid = np.flatnonzero(curves.demand <= planner.BUDGET)
        if not len(valid):
            break
        added = curves.controls[valid]
        nominal = surface.camera_frame(curves.path[valid], origin)
        predicted = weights.forecast(route, added, origin, nominal)
        stride = 2 if level < 2 else 1
        gaps, _ = planner.evaluate(nominal[:, ::stride], predicted[:, ::stride], boxes)
        value, bound = merit(curves, valid, gaps, boxes, predicted - nominal)
        shifts = np.vstack([shifts, added])
        score = np.r_[score, value]
        margin = np.r_[margin, bound]
    feasible = np.flatnonzero(margin >= RETAIN)
    order = np.argsort(score[feasible], kind="stable")
    wide = np.argsort(-margin[feasible], kind="stable")
    pool = np.r_[order[:16], wide[:8], order]
    _, first = np.unique(pool, return_index=True)
    keep = feasible[pool[np.sort(first)[: planner.FINALISTS]]]
    return len(shifts), shifts[keep]


def pick(route, origin, seen, original, weights, *, native=True):
    boxes = original.boxes
    count, short = shortlist(route, origin, boxes, weights)
    if not len(short):
        return Decision("no_path", count)
    curves = paths.geometry(route, short)
    nominal = surface.camera_frame(curves.path, origin)
    predicted = weights.forecast(route, short, origin, nominal)
    gaps, bounds = planner.evaluate(nominal, predicted, boxes, fine=True)
    eligible = passes(gaps, boxes, bounds) & (curves.demand <= planner.BUDGET)
    available = int(eligible.sum())
    if not available:
        return Decision("no_path", count)
    support = surface.sweep(seen, curves.path, origin, native=native).exposure
    eligible &= support >= planner.CFG.min_support
    supported = int(eligible.sum())
    if not supported:
        return Decision("route_unobserved", count, available)
    ids = np.flatnonzero(eligible)
    cost, _ = merit(curves, ids, gaps[ids], boxes, predicted[ids] - nominal[ids])
    for i in ids[np.argsort(cost, kind="stable")]:
        controls = short[i]
        if np.any(controls):
            curve = paths.geometry(route, controls[None])
            command = paths.schedule(curve, 0, taper=planner.CFG.taper)
            path = command.poses
        else:
            command = route
            path = command.sample(np.arange(paths.MOVING + 1))[0]
        timed = planner.interpolate(surface.camera_frame(path[None], origin))
        actual = np.minimum(gaps[i], geometry.clearance(timed, boxes)[0])
        allowance = float(max(bounds[i], geometry.sampling_allowance(timed)[0]))
        if not passes(actual, boxes, allowance):
            continue
        # The original generic arrival checker gets the shaft margin. The
        # physically different tire criterion is independently checked here.
        base = original.proposal
        plan = choice.Proposal(
            command,
            "",
            supported,
            count,
            base.original_gap,
            float(actual[:, 0].min()),
            float(support[i]),
            float(curves.demand[i]),
            tuple(map(float, controls)),
            base.raised,
        )
        review = planner.Review(
            plan, boxes, original.endpoint, actual, allowance, predicted[i]
        )
        return Decision(
            "released", count, available, supported, strict(actual, allowance), review
        )
    return Decision("no_scheduled_path", count, available, supported)


def select(route, origin, original, fallback, preview, mask, weights, *, native=True):
    """Do not weaken an evidence, budget, endpoint or scheduled-path veto."""
    plan = original.proposal
    if not plan.held:
        return Decision("unchanged")
    if plan.reason not in gate.CLEARANCE_HOLDS:
        return Decision("original_veto")
    if fallback:
        return Decision("fallback")
    if original.endpoint is None or not 1 <= len(original.boxes) <= 32:
        return Decision("unsupported_geometry")
    if not passes(original.endpoint, original.boxes, 0.0):
        return Decision("terminal_blocked")
    seen = surface.survey(preview, contour=mask)
    if seen.reason:
        return Decision("missing_evidence")
    return pick(route, origin, seen, original, weights, native=native)
