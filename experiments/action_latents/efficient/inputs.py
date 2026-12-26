"""Drop-in, pure-observation reader for the original simulation menu.

Only the three summaries actually used by the paired suspension model
are requested. The other original data products remain available from the
frozen study implementation. This adapter cannot change its fitted models.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from contact_study import evidence, predict
from rover_dynamics.observations import History
from terrain_forecast.observer import Observer
from .. import observe, portable


@lru_cache(maxsize=1)
def offsets():
    base = evidence.front()
    grid = np.empty((2, 3, 7, 2), np.float32)
    grid[..., 0] = (
        base[:, 0, None, None] + np.asarray(evidence.AXIAL, "f")[None, :, None]
    )
    grid[..., 1] = base[:, 1, None, None] + np.array([1, -1], "f")[
        :, None, None
    ] * np.asarray(evidence.LATERAL, "f")
    grid.flags.writeable = False
    return grid


def samples(field, plans, prior, twist):
    import _future_inputs

    frames = np.empty((7, 20, 5), np.float32)
    if prior.shape != (7, 20, 3) or prior.dtype != np.float32:
        raise ValueError("invalid prior shape or type")
    frames[:, :, :3] = prior
    np.cos(prior[:, :, 2], out=frames[:, :, 3])
    np.sin(prior[:, :, 2], out=frames[:, :, 4])
    return _future_inputs.evidence(
        field, offsets(), frames, plans, np.ascontiguousarray(twist)
    )


@dataclass(frozen=True)
class Reader:
    base: observe.Reader

    @classmethod
    def load(cls, reference=portable.ROOT / "reference"):
        import _future_inputs

        if not callable(_future_inputs.evidence) or not callable(_future_inputs.colors):
            raise ValueError("missing observation kernel")
        return cls(observe.Reader.load(reference, native=True))

    def inspect(self, *, video, disparity, past, gyro, plans, encoder=None):
        """Produce the study's exact public fields for one supported observation."""
        import _future_inputs

        engine = self.base
        if engine.screen.name != "paired":
            raise ValueError("requires paired contact readout")
        if (
            disparity.shape != observe.SHAPE
            or disparity.dtype != np.uint16
            or gyro.shape != (20,)
            or past.shape != (20, 2)
        ):
            raise ValueError("sensor input")
        raw = _future_inputs.colors(np.ascontiguousarray(video))
        plans = np.ascontiguousarray(plans)
        simple, twist = observe.rigid(plans)
        rates = encoder if encoder is not None else np.zeros((20, 6), np.float32)
        h = History(past[None], rates[None], gyro[None])
        h.validate()
        planner = engine.planner
        if encoder is None:
            plane = planner.backend.project(disparity)
            base = paired = simple
            expected = error = np.zeros_like(simple[..., 0])
        else:
            frame = Observer.capture(
                planner.motion, h, disparity, backend=planner.backend
            )
            plane = frame.terrain
            motion = frame.inputs(plans)
            choice = planner.wheel.predict(motion)
            base = motion.baseline
            paired = choice.path.astype("<f4")
            expected = choice.tilt.astype("<f4")
            twist = motion.dynamics[:, :, 2:5]
            wheel = motion.dynamics[:, :, 5:7].mean(-1)
            error = np.cumsum((wheel - twist[..., 0]) * 0.1, axis=1)
        if not np.isfinite(paired).all() or np.max(np.abs(paired[:, -1])) > 20:
            raise ValueError("endpoint range")
        timeline, link, coverage = samples(plane.field, plans, base, twist)
        if plane.reason and np.any(coverage):
            raise ValueError("unexpected support without a valid terrain field")
        risk = predict.event_probability(
            predict.contact_rates(timeline, engine.screen.weights)
        )
        return dict(
            camera=raw,
            history=np.column_stack((past, gyro, rates)).astype("<f4"),
            terrain=observe.compress_map(plane.field),
            timeline=timeline.astype("<f2"),
            plans=plans.astype("<f4"),
            rigid=simple,
            adaptive=base,
            paired=paired,
            slip_prior=error.astype("<f4"),
            tilt_prior=expected,
            support=(not plane.reason) & (coverage >= evidence.MIN_SEEN),
            link=link,
            risk=risk,
        )


def load(
    models=portable.ROOT / "models",
    name="student",
    reference=portable.ROOT / "reference",
):
    """Use the same clock, menu checks, readout and forecast validation."""
    names = ("sadl", "second", "third") if name == "ensemble" else (name,)
    return portable.Replay(
        Reader.load(reference), tuple(portable.Predictor.load(models, k) for k in names)
    )
