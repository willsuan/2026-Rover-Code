"""Choose between two complete simulator references using preflight data only."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from corridor_study import paths, surface

from . import geometry, planner


CLEARANCE_HOLDS = ("terminal_clearance", "no_swept_route", "no_scheduled_clearance")
RULES = ("fallback", "effort", "learned", "any_departure")
INPUTS = (
    "shaft_m",
    "tire_m",
    "blocks",
    "demand_m",
    "last_turn_rad",
    "terminal_yaw_rad",
)


@dataclass(frozen=True)
class Option:
    shaft: float
    tire: float
    sampling: float
    blocks: int
    demand: float
    turn: float
    yaw: float

    def inputs(self):
        return np.array(
            [
                np.clip(self.shaft, -0.020, 0.100),
                np.clip(self.tire, -0.100, 0.100),
                self.blocks,
                self.demand,
                self.turn,
                self.yaw,
            ]
        )


def inspect(route, measured, plan, boxes, residuals):
    """Recheck each original command against both spatial estimates and its timing."""
    if plan.held or len(boxes) > 32:
        return None
    controls = np.array([plan.knots])
    curve = paths.geometry(route, controls)
    path = surface.camera_frame(curve.path, measured)
    predicted = residuals.forecast(route, controls, measured, path)
    shaft = tire = 0.5
    allowance = 0.0
    if len(boxes):
        gaps, sampling = planner.evaluate(path, predicted, boxes, fine=True)
        if isinstance(plan.command, paths.Route):
            timed = plan.command.sample(np.arange(paths.MOVING + 1))[0]
        else:
            timed = plan.command.poses
        schedule = planner.interpolate(surface.camera_frame(timed[None], measured))
        margins = np.minimum(gaps, geometry.clearance(schedule, boxes))
        shaft, tire = margins.min(axis=(0, 1))
        allowance = max(sampling[0], geometry.sampling_allowance(schedule)[0])
    return Option(
        float(shaft),
        float(tire),
        float(allowance),
        len(boxes),
        float(curve.demand[0]),
        float(np.abs(np.diff(curve.path[0, -21:, 2])).sum()),
        float(abs(predicted[0, -1, 2] - path[0, -1, 2])),
    )


def logistic(value):
    return 1.0 / (1.0 + np.exp(-np.clip(value, -40.0, 40.0)))


@dataclass(frozen=True)
class Weights:
    center: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray

    def __post_init__(self):
        n = len(INPUTS)
        for a, shape in (
            (self.center, (n,)),
            (self.scale, (n,)),
            (self.coefficients, (n + 1, 2)),
        ):
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError("gate model dimensions or values")
            a.flags.writeable = False
        if (self.scale <= 0).any():
            raise ValueError("invalid gate feature scale")

    def scores(self, option):
        x = np.clip((option.inputs() - self.center) / self.scale, -4, 4)
        return logistic(np.r_[1.0, x] @ self.coefficients)

    def value(self, option):
        arrival, strike = self.scores(option)
        return float(arrival - 3.0 * strike)


def fit(x, labels):
    """Independent regularized arrival and strike logits on earlier departures."""
    if (
        x.ndim != 2
        or x.shape[1] != len(INPUTS)
        or len(x) < 2
        or not np.isfinite(x).all()
        or labels.shape != (len(x), 2)
        or labels.dtype != np.bool_
        or labels.all(axis=1).any()
    ):
        raise ValueError("gate training observations")
    center = x.mean(axis=0)
    scale = np.maximum(1e-6, x.std(axis=0))
    z = np.column_stack((np.ones(len(x)), np.clip((x - center) / scale, -4, 4)))
    penalty = np.diag([0.05] + [6.0] * len(INPUTS))
    coefficients = np.zeros((z.shape[1], 2))
    for j in range(2):
        beta = coefficients[:, j]
        for _ in range(18):
            p = logistic(z @ beta)
            gradient = z.T @ (p - labels[:, j]) + penalty @ beta
            hessian = z.T @ ((p * (1 - p))[:, None] * z) + penalty
            beta -= np.linalg.solve(hessian, gradient)
    return Weights(center, scale, coefficients)


def choose(selected, candidate, earlier, proposed, weights):
    """Each comparator receives the same precomputed routes and diagnostics."""
    if not candidate.held and proposed is None:
        raise ValueError("missing swept proposal")
    old = weights.value(earlier) if earlier is not None else None
    current = weights.value(proposed) if proposed is not None else None
    eligible = (
        not selected.held
        and earlier is not None
        and selected.support >= planner.CFG.min_support
        and earlier.shaft >= 0.020
        and earlier.shaft > earlier.sampling
        and earlier.tire >= -0.100
        and (not candidate.held or candidate.reason in CLEARANCE_HOLDS)
    )

    def name(use_earlier):
        return "selected" if use_earlier else "candidate"

    return dict(
        fallback=name(eligible and candidate.held),
        effort=name(eligible and (candidate.held or earlier.demand < proposed.demand)),
        learned=name(eligible and (candidate.held or old > current + 0.10)),
        any_departure=name(candidate.held and not selected.held),
    )


def evaluate(route, measured, selected, candidate, residuals, weights):
    """No future imagery, world positions or impact variables at this boundary."""
    old = inspect(route, measured, selected, candidate.boxes, residuals)
    new = inspect(route, measured, candidate.proposal, candidate.boxes, residuals)
    return choose(selected, candidate.proposal, old, new, weights)
