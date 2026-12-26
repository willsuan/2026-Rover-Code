"""Rank departure paths under nominal and learned tracking predictions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from corridor_study import choice, paths, surface
from terrain_forecast.preview import RES, X_MIN, Y_MIN

from . import geometry, model


@dataclass(frozen=True)
class Settings:
    # The motion and coverage limits match the earlier detour study.
    speed: float = 0.915
    taper: int = 10
    min_support: float = 0.48
    reserve: float = 0.012


CFG = Settings()
BUDGET = paths.DT * (paths.MOVING - CFG.taper) * CFG.speed
FINE_STEPS = 4
FINALISTS = 24


@dataclass(frozen=True)
class Review:
    proposal: choice.Proposal
    boxes: np.ndarray
    # Values are signed, in metres. The tire number is a separating-axis
    # margin, not measured penetration or a probability of contact.
    endpoint: np.ndarray | None
    breakdown: np.ndarray | None
    sampling: float | None
    forecast: np.ndarray | None


def search_offsets(previous, score, margin, level):
    """Refine both low-cost and large-margin candidates on a 3-D lattice."""
    demand = np.argsort(score, kind="stable")[:7]
    gaps = np.argsort(-margin + 0.002 * score, kind="stable")[:4]
    chosen = previous[np.unique(np.r_[demand, gaps])]
    # Work in units of 1.25 mm, so the initial 90 mm spacing permits
    # three exact bisections. Keep offsets within the old +/-720 mm range.
    step = 72 >> level
    directions = np.indices((3, 3, 3)).reshape(3, -1).T - 1
    center = np.rint(chosen * 800).astype(int)
    extra = (center[:, None] + step * directions).reshape(-1, 3)
    all_rows = np.r_[np.rint(previous * 800).astype(int), extra]
    _, key = np.unique(all_rows, axis=0, return_index=True)
    key = key[(key >= len(previous)) & (abs(all_rows[key]).max(axis=1) <= 576)]
    return all_rows[np.sort(key)] / 800.0


def merit(curves, ids, clearance, target, forecast):
    """Trade steering effort against shortfalls from a preferred gap."""
    path = curves.path[ids]
    turn = np.diff(path[:, :, 2], axis=1)
    shortfall = np.maximum(0.0, target[None] - clearance.min(axis=2))
    margin = clearance.min(axis=(1, 2))
    cost = (
        curves.demand[ids]
        + 0.7 * abs(turn[:, -20:]).sum(axis=1)
        + 0.22 * abs(path[:, :, 2]).max(axis=1)
        + 0.45 * 32 * (turn**2).sum(axis=1)
        + 0.18 * abs(curves.controls[ids]).max(axis=1)
        + 4.5 * abs(forecast[:, -1, 1])
        + 0.7 * abs(forecast[:, -1, 2])
        + 150 * (shortfall**2).sum(axis=1)
        + 45 * np.maximum(0.0, 0.035 - margin)
        + 100 * np.maximum(0.0, CFG.reserve - margin)
    )
    return cost, margin


def interpolate(local):
    """Densify each linear segment including its yaw, without wraparound."""
    f = np.arange(FINE_STEPS) / FINE_STEPS
    step = np.diff(local, axis=1)
    points = local[:, :-1, None] + step[:, :, None] * f[None, None, :, None]
    return np.concatenate((points.reshape(len(local), -1, 3), local[:, -1:]), axis=1)


def evaluate(local, predicted, boxes, *, fine=False, tips=False):
    """Minimum across both possible sweeps for every link/tire and block."""
    batch = np.concatenate((local, predicted))
    poses = interpolate(batch) if fine else batch
    values = geometry.clearance(poses, boxes, tips=tips)
    if fine:
        sampling = geometry.sampling_allowance(poses)
    else:
        sampling = np.zeros(len(poses))
    n = len(local)
    return np.minimum(values[:n], values[n:]), np.maximum(sampling[:n], sampling[n:])


def search(route, origin, boxes, weights, *, motion=True, tips=False):
    controls = np.empty((0, 3))
    score = np.empty(0)
    margin = np.empty(0)
    target = np.clip(0.070 + 0.020 * (boxes[:, 0] - 1.0), 0.065, 0.095)
    for level in range(4):
        if level == 0:
            curves = paths.attainable(route, BUDGET)
        else:
            more = search_offsets(controls, score, margin, level)
            if not len(more):
                break
            curves = paths.geometry(route, more)
        ids = np.flatnonzero(curves.demand <= BUDGET)
        if not len(ids):
            break
        shifts = curves.controls[ids]
        local = surface.camera_frame(curves.path[ids], origin)
        predicted = weights.forecast(route, shifts, origin, local) if motion else local
        # Coarse pruning is heuristic. Re-evaluate the shortlist below.
        stride = 2 if level < 2 else 1
        gaps, _ = evaluate(local[:, ::stride], predicted[:, ::stride], boxes, tips=tips)
        value, low = merit(curves, ids, gaps, target, predicted - local)
        score = np.r_[score, value]
        margin = np.r_[margin, low]
        controls = np.r_[controls, shifts]
    return controls, score, margin


def guard_edges(boxes, preview):
    """Expand the near face if fewer than half the approach cells were measured."""
    output = boxes.copy()
    grid = preview.field[1] >= 0.30
    forward = X_MIN + (np.arange(grid.shape[1]) + 0.5) * RES
    left = Y_MIN + (np.arange(grid.shape[0]) + 0.5) * RES
    for b in output:
        if b[0] < 1.65:
            approach = (forward >= b[0] - 0.20) & (forward < b[0] + 0.025)
            lateral = (left >= b[1]) & (left <= b[3])
            band = approach[None] & lateral[:, None]
            if not band.any() or grid[band].mean() < 0.50:
                b[0] -= 0.10
    return output


def select(
    route,
    measured,
    preview,
    prediction,
    weights,
    *,
    motion=True,
    tips=False,
    native=True,
):
    """One parked stereo survey. No future input or simulator state."""
    raised = prediction.risk >= model.THRESHOLD
    seen = surface.survey(preview, contour=raised)
    count = int(raised.sum())
    boxes = weights.boxes(prediction.risk, prediction.height)
    # Give the predicted top a small upward margin for residual height error.
    boxes[:, 4] += np.where(boxes[:, 0] < 1.65, 0.006, 0.010)
    boxes = guard_edges(boxes, preview)
    endpoint = None
    original = None

    def hold(reason, n=0):
        stopped = choice.Proposal(
            None, reason, 0, n, original, None, None, None, None, count
        )
        return Review(stopped, boxes, endpoint, None, None, None)

    if seen.reason:
        return hold(seen.reason)
    if len(boxes) > 32:
        return hold("fragmented_surface")
    base = paths.geometry(route, np.zeros((1, 3)))
    if not len(boxes):
        support = surface.sweep(seen, base.path, measured, native=native).exposure[0]
        if base.demand[0] > BUDGET:
            return hold("wheel_demand", 1)
        if support < CFG.min_support:
            return hold("route_unobserved", 1)
        proposal = choice.Proposal(
            route,
            "",
            1,
            1,
            None,
            None,
            float(support),
            float(base.demand[0]),
            (0.0, 0.0, 0.0),
            count,
        )
        return Review(proposal, boxes, None, None, None, None)

    direct = surface.camera_frame(base.path, measured)
    original = float(geometry.clearance(direct, boxes, tips=tips).min())
    endpoint = geometry.clearance(direct[:, -1:], boxes, tips=tips)[0]
    # All candidates share the same final pose. Do not buy clearance by
    # changing the target or using the scoring tolerance as an offset.
    if endpoint.min() < CFG.reserve:
        return hold("terminal_clearance", 1)

    controls, score, margin = search(
        route, measured, boxes, weights, motion=motion, tips=tips
    )
    possible = np.flatnonzero(margin >= CFG.reserve)
    if not len(possible):
        return hold("no_swept_route", len(controls))
    # Include alternate basins. A low-effort cluster can share one missed
    # contact between coarse samples, even if all candidates look feasible.
    ranked = np.argsort(score[possible], kind="stable")
    roomy = np.argsort(
        score[possible] - 12.0 * np.minimum(0.06, margin[possible]), kind="stable"
    )
    widest = np.argsort(-margin[possible], kind="stable")
    choices = np.r_[ranked[:12], roomy[:8], widest[:4], ranked]
    _, keep = np.unique(choices, return_index=True)
    top = possible[choices[np.sort(keep)[:FINALISTS]]]
    curves = paths.geometry(route, controls[top])
    local = surface.camera_frame(curves.path, measured)
    predicted = (
        weights.forecast(route, controls[top], measured, local) if motion else local
    )
    gaps, sampling = evaluate(local, predicted, boxes, fine=True, tips=tips)
    worst = gaps.min(axis=(1, 2))
    support = surface.sweep(seen, curves.path, measured, native=native).exposure
    admissible = (
        (worst >= CFG.reserve) & (worst > sampling) & (support >= CFG.min_support)
    )
    if not admissible.any():
        reason = (
            "route_unobserved" if support.max() < CFG.min_support else "no_swept_route"
        )
        return hold(reason, len(controls))

    target = np.clip(0.070 + 0.020 * (boxes[:, 0] - 1.0), 0.065, 0.095)
    refined, _ = merit(curves, np.arange(len(top)), gaps, target, predicted - local)
    for index in np.argsort(np.where(admissible, refined, np.inf), kind="stable"):
        k = int(index)
        if not admissible[k]:
            break
        knots = tuple(map(float, controls[top[k]]))
        if any(knots):
            one = paths.geometry(route, curves.controls[k : k + 1])
            command = paths.schedule(one, 0, taper=CFG.taper)
            executed = command.poses
        else:
            command = route
            executed = route.sample(np.arange(paths.MOVING + 1))[0]
        # Timing interpolates the spatial curve at new points. Check
        # those connecting chords too, before allowing this route.
        schedule = interpolate(surface.camera_frame(executed[None], measured))
        actual_gap = geometry.clearance(schedule, boxes, tips=tips)[0]
        gaps[k] = np.minimum(gaps[k], actual_gap)
        worst[k] = gaps[k].min()
        sampling[k] = max(sampling[k], geometry.sampling_allowance(schedule)[0])
        if worst[k] >= CFG.reserve and worst[k] > sampling[k]:
            return Review(
                choice.Proposal(
                    command,
                    "",
                    int(admissible.sum()),
                    len(controls),
                    original,
                    float(worst[k]),
                    float(support[k]),
                    float(curves.demand[k]),
                    knots,
                    count,
                ),
                boxes,
                endpoint,
                gaps[k],
                float(sampling[k]),
                predicted[k],
            )
        admissible[k] = False
    return hold("no_scheduled_clearance", len(controls))
