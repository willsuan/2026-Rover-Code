"""Optional CPU replay for a width-32 model. No training libraries required."""

from __future__ import annotations

import numpy as np

from .dataset import SOURCES, Query
from .predict import Model


class Compact:
    """Snapshot parameters once. Return metre/radian paths and rad/s wheel estimates."""

    def __init__(self, model: Model, *, rational=False):
        import _rover_motion

        if model.recipe["width"] != 32 or not model.context:
            raise ValueError("expected width-32 motion model")
        engine = _rover_motion.Rational if rational else _rover_motion.Standard
        self.identity = model.identity
        self.engines = {}
        for name, c in model.context.items():
            if c.name != name or name not in SOURCES:
                raise ValueError("wrong context")
            domain = tuple(SOURCES).index(name)
            self.engines[name] = engine(model.state, c, domain)

    def rollout(self, name: str, q: Query):
        if any(value.dtype.kind != "f" for value in (q.initial, q.commands)):
            raise ValueError("expected floating-point commands and initial state")
        return self.engines[name].rollout(
            np.ascontiguousarray(q.initial, dtype=np.float64),
            np.ascontiguousarray(q.commands, dtype=np.float64),
        )

    def predict(self, name: str, q: Query):
        return self.rollout(name, q)[0]
