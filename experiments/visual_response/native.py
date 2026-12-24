"""Optional C++17 neural inference on one immutable camera history."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from rover_dynamics.motion import integrate
from . import features as F, predict, response as R, window


@dataclass(frozen=True)
class State:
    context: F.Context
    session: object
    share: bool

    def evaluate(self, plans):
        window.check(plans, 1)
        if len(plans) > 256:
            raise ValueError("at most 256 plans")
        proposal = self.context.offer(plans)
        raw, distinct = self.session.forecast(
            np.ascontiguousarray(proposal.basis), self.share
        )
        n = len(plans)
        y = (
            proposal.base
            + 0.5 * (raw[:n] + raw[n:] * F.SIGN) * F.SCALE * proposal.activity
        )
        if not np.isfinite(y).all():
            raise ValueError("non-finite motion forecast")
        return R.Forecast(integrate(y), y), distinct

    def predict(self, plans):
        return self.evaluate(plans)[0]


class Model:
    kind = "recurrent"

    def __init__(self, model: predict.Model, *, share=True, rational=True):
        if (
            not isinstance(model, predict.Model)
            or model.kind != self.kind
            or type(share) is not bool
            or type(rational) is not bool
        ):
            raise ValueError("native recurrent configuration")
        import _camera_response as native

        engine = native.Rational if rational else native.Standard
        self.engine = engine(
            {k: np.ascontiguousarray(v) for k, v in model.weights.items()}
        )
        self.share = share
        self.rational = rational
        self.backend = native.backend
        self.key = model.key

    def condition(self, history):
        if not isinstance(history, window.History) or len(history.actions) != 1:
            raise ValueError("one measured history required")
        h = window.History(history.actions.copy(), history.motion.copy())
        h.actions.flags.writeable = False
        h.motion.flags.writeable = False
        c = F.condition(h)
        views = np.concatenate((c.history, F.mirror_history(c.history)))
        stats = np.concatenate((c.stats, F.reflect_stats(c.stats)))
        conditioned = self.engine.condition(
            np.ascontiguousarray(views), np.ascontiguousarray(stats)
        )
        return State(c, conditioned, self.share)
