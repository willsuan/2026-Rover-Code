"""Make a frozen set of estimates available to an isolated planner."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from rover_dynamics import predict as earlier
from rover_dynamics.observations import History, check
from response_study import predict as rolling
from .features import describe

NAMES = ("previous", "refit", "direct", "hybrid")
LOCAL = NAMES[:2]
SIGN = np.array([1, -1, -1])


def load(prior, response, names=NAMES):
    if (
        not names
        or tuple(k for k in NAMES if k in names) != tuple(names)
        or "hybrid" not in names
    ):
        raise ValueError("specialist order")
    fitted = {}
    for key in names:
        loc = prior if key == "previous" else response / key
        if key in LOCAL:
            model = earlier.Model.load(loc)
            if model.kind != "adaptive":
                raise ValueError("unknown local predictor")
        else:
            model = rolling.Model.load(loc)
            if model.kind != key:
                raise ValueError("unknown recurrent predictor")
        fitted[key] = model
    return fitted


@dataclass(frozen=True)
class Forecasts:
    twist: np.ndarray  # example, expert, time, body axis
    original: np.ndarray | None


@dataclass(frozen=True)
class Context:
    observed: np.ndarray
    contexts: dict
    reversed: dict

    def motions(self, plan, *, retain=False):
        if (
            plan.ndim != 3
            or not 1 <= len(plan) <= 1024
            or len(self.observed) not in (1, len(plan))
            or not 1 <= plan.shape[1] <= 30
        ):
            raise ValueError("request shape")
        check("proposed wheels", plan, (*plan.shape[:2], 2), 1.200001)
        paired = []
        initial = []
        for key, ctx in self.contexts.items():
            value = ctx.predict(plan).twist.astype(float, copy=False)
            if key in self.reversed:
                # Two local estimators include a finite-sample asymmetry.
                # Average the original with the inverse of a mirrored query.
                if retain:
                    initial.append(value)
                other = self.reversed[key].predict(plan[..., ::-1]).twist
                value = 0.5 * (value + other * SIGN)
            paired.append(value)
        field = np.stack(paired, axis=1)
        if not np.isfinite(field).all():
            raise ValueError("invalid specialist response")
        return Forecasts(field, np.stack(initial, axis=1) if initial else None)


def condition(history: History, models):
    history.validate()
    if not 1 <= len(history.actions) <= 512:
        raise ValueError("history count")
    states = {k: m.condition(history) for k, m in models.items()}
    reflected = {
        k: m.condition(history.mirrored()) for k, m in models.items() if k in LOCAL
    }
    x = describe(history, states["hybrid"].estimated)
    return Context(x, states, reflected)
