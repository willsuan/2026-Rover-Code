"""Comparative path rollouts and empirical endpoint uncertainty for known conditions."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .context import reflected
from .dataset import Query
from .metrics import errors
from .predict import rollout


@dataclass(frozen=True)
class Forecast:
    path: np.ndarray  # batch, step, x/y/yaw
    members: np.ndarray  # member, batch, step, x/y/yaw
    factors: np.ndarray  # end-of-window spread predictors
    units: np.ndarray  # 2 s translation and yaw scales


def same_fit(a, b):
    """Only the coefficient roundoff may differ across BLAS implementations."""
    if a.keys() != b.keys():
        return False
    for name, c in a.items():
        other = b[name]
        if (c.name, c.speed, c.turn) != (other.name, other.speed, other.turn):
            return False
        for p, q in ((c.nominal, other.nominal), (c.bounded, other.bounded)):
            if (p.scale, p.delay, p.tau, p.nonlinear, p.actuator) != (
                q.scale,
                q.delay,
                q.tau,
                q.nonlinear,
                q.actuator,
            ) or not np.allclose(p.coefficients, q.coefficients, rtol=1e-9, atol=1e-10):
                return False
    return True


class Ensemble:
    def __init__(self, models):
        self.models = tuple(models)
        if not self.models or len({m.identity for m in self.models}) != len(
            self.models
        ):
            raise ValueError("empty or duplicate ensemble")
        for i, m in enumerate(self.models):
            if any(
                all(np.array_equal(v, other.state[k]) for k, v in m.state.items())
                for other in self.models[:i]
            ):
                raise ValueError("duplicate weights")
        self.context = self.models[0].context
        if not all(same_fit(self.context, m.context) for m in self.models[1:]):
            raise ValueError("inconsistent calibration")

    def predict(self, name, q):
        c = self.context[name]
        # Evaluate both polarities in a single batch. The model of a physical
        # left/right asymmetry may be biased by this, so retain all members.
        rev = reflected(q)
        both = Query(
            np.concatenate((q.commands, rev.commands)),
            np.concatenate((q.initial, rev.initial)),
        )
        inputs = c.prepare(both)
        branches = []
        for model in self.models:
            a, b = np.split(rollout(model.state, inputs)[0], 2)
            branches.extend([a, b * [1, -1, -1]])
        members = np.stack(branches)
        path = members.mean(0)
        if not np.isfinite(path).all():
            raise ValueError("nonfinite ensemble")
        # Work in continuous turns so disagreement by a full revolution counts.
        sd = (members[:, :, -1] - path[None, :, -1]).std(0)
        spread = np.column_stack([np.hypot(sd[:, 0], sd[:, 1]), sd[:, 2]])
        units = 2 * np.array([c.speed, c.turn])
        travel = np.diff(path, axis=1, prepend=np.zeros_like(path[:, :1]))
        distance = np.linalg.norm(travel[:, :, :2], axis=-1).sum(1)
        angle = abs(travel[:, :, 2]).sum(1)
        command_change = np.diff(q.commands, axis=1, prepend=q.initial[:, None, :])
        factors = np.column_stack(
            (
                np.ones(len(q.initial)),
                np.log1p(20 * spread / units),
                np.log1p(distance / units[0]),
                np.log1p(angle / units[1]),
                np.log1p(
                    np.linalg.norm(command_change, axis=2).sum(1) / c.nominal.scale
                ),
            )
        )
        return Forecast(path, members, factors, units)


def fit_scale(development):
    """Learn error scale from development residuals only, with ridge shrinkage."""
    design, labels = [], []
    for data, pred in development:
        design.append(pred.factors)
        labels.append(np.log(0.005 + errors(data, pred.path) / pred.units))
    x, y = np.vstack(design), np.vstack(labels)
    penalty = np.eye(x.shape[1]) * 2
    penalty[0, 0] = 0
    gram = np.einsum("bi,bj->ij", x, x)
    rhs = np.einsum("bi,bj->ij", x, y)
    return np.linalg.solve(gram + penalty, rhs)


def scale(pred, beta):
    if beta is None:
        return np.broadcast_to(pred.units, (len(pred.path), 2)).copy()
    return pred.units * np.exp(
        np.clip(np.einsum("bi,ij->bj", pred.factors, beta), -6, 1)
    )


def calibrate(actual_errors, scales, level=0.9):
    """One joint score per maneuver. Do not treat rows as independent."""
    if not (
        0 < level < 1
        and actual_errors.shape == scales.shape
        and actual_errors.ndim == 2
        and actual_errors.shape[1] == 2
        and len(scales) % 3 == 0
        and np.isfinite(scales).all()
        and np.isfinite(actual_errors).all()
        and np.min(scales, initial=1) > 0
        and np.min(actual_errors, initial=0) >= 0
    ):
        raise ValueError("calibration inputs")
    scores = (actual_errors / scales).reshape(-1, 6).max(1)
    rank = math.ceil((len(scores) + 1) * level)
    if rank > len(scores):
        raise ValueError("too few independent blocks for a finite quantile")
    return float(np.sort(scores)[rank - 1])


def assess(actual_errors, radii):
    """Measure both grouped coverage and window coverage without censoring."""
    if (
        actual_errors.shape != radii.shape
        or actual_errors.ndim != 2
        or actual_errors.shape[1] != 2
        or not len(radii)
        or len(radii) % 3
        or not np.isfinite(radii).all()
        or np.min(radii) < 0
        or not np.isfinite(actual_errors).all()
        or np.min(actual_errors) < 0
    ):
        raise ValueError("evaluation inputs")
    ok = (actual_errors <= radii).all(1)
    blocks = ok.reshape(-1, 3).all(1)
    return dict(
        all_windows=len(ok),
        covered_windows=int(ok.sum()),
        all_groups=len(blocks),
        covered_groups=int(blocks.sum()),
        empirical_group_fraction=float(blocks.mean()),
        median_position_radius_m=float(np.median(radii[:, 0])),
        median_yaw_radius_rad=float(np.median(radii[:, 1])),
        full_circle=int(np.sum(radii[:, 1] >= np.pi)),
    )
