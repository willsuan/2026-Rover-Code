"""No simulator access. Plan from completed commands and measured body motion."""

from __future__ import annotations
from dataclasses import dataclass

import numpy as np
from rover_dynamics.observations import PAST, FUTURE
from rover_replay.records import natural
from trajectory_study import planner, trials, route
from visual_response import response, window

SIMPLE = ("local", "fix", "camera")
PREDICTIVE = ("fixed", "identified", "learned", "blind")
ARMS = SIMPLE + PREDICTIVE
OPTICAL = ("camera", "fixed", "identified", "learned")
NEURAL = ("learned", "blind")


@dataclass(frozen=True)
class Query:
    history: window.History
    goal: route.Target

    def validate(self):
        g = self.goal
        if (
            len(self.history.actions) != 1
            or not isinstance(g, route.Target)
            or natural(g.interval, 0, route.MOVING - 1) % route.INTERVALS
            or g.path.shape != (FUTURE + 1, 3)
            or g.rates.shape != (FUTURE, 2)
            or not np.isfinite(g.path).all()
            or not np.isfinite(g.rates).all()
        ):
            raise ValueError("invalid motion forecast request")


class Predictor:
    def __init__(self, kind, network=None):
        if kind not in PREDICTIVE or (network is not None) != (kind in NEURAL):
            raise ValueError("tracking forecast settings")
        self.kind = kind
        self.model = network

    def prepare(self, name, obs):
        if name != self.kind:
            raise ValueError("different response method")
        h = obs.history
        forecast = (
            self.model.condition(h)
            if self.kind in NEURAL
            else response.condition(h, fixed=self.kind == "fixed")
        )
        return lambda plans: (forecast.predict(plans).path, None), ""


def decision(kind, goal, commands, motion, previous=None, network=None):
    """Accept *only* a finished prefix. The first 2 s before departure were at rest."""
    at = natural(goal.interval, 0, route.MOVING - 1)
    if (
        kind not in ARMS
        or at % route.INTERVALS
        or (previous is None) != (at == 0)
        or commands.shape != (at, 2)
        or motion.shape != (at, 3)
        or not np.isfinite(commands).all()
        or not np.isfinite(motion).all()
        or (at and np.max(abs(commands)) > route.MAX_SPEED + 1e-6)
    ):
        raise ValueError("invalid decision history")
    if kind in SIMPLE:
        if network is not None:
            raise ValueError("unexpected response model")
        return planner.Choice(
            route.reference_plan(goal, trials.GAINS), None, None, None, "", 1
        )

    def past(a):
        k = min(at, PAST)
        x = np.zeros((1, PAST, a.shape[1]), dtype=np.float32)
        if k:
            x[0, -k:] = a[-k:]
        return x

    inputs = window.History(past(commands), past(motion))
    bank = Predictor(kind, network)
    return planner.select(
        kind,
        Query(inputs, goal),
        bank,
        0,
        previous=previous,
        gains=trials.GAINS,
        search=trials.SEARCH,
    )
