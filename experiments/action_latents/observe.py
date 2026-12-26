"""Portable pre-decision feature extraction with explicit sensor availability.

The reference paths below are predictions from old, separately trained fits.
This module has no physics state, future pose, target view or contact inputs.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from contact_study import evidence, predict
from rover_dynamics.motion import integrate
from rover_dynamics.observations import History, TRACK
from terrain_forecast.observer import Observer
from terrain_forecast.sensor import SHAPE

CONTEXT = "ba0e08850f88e781eb98ce985d2b7e522eccfe20fc020880e999f9b9541f6bd6"
# Exact published-study reference identities. Fresh fits require a new panel.
REFERENCE = (
    "234f83e68595026fa84796d7ddb37f6a6b54085c933c99ce2083173929e66a0b",
    "8579be79823f1521e8ddfaf54da91cb0e686cdcc8d636d9e46dbc2d06f9b8797",
    "c6bd89527d5eab1af32cecec075120bb5de2579225309822dfa3839d59540539",
)


def rigid(plans):
    """Exact planar integration with no tire slip and no motor dynamics."""
    if (
        not isinstance(plans, np.ndarray)
        or plans.dtype.kind != "f"
        or plans.shape != (7, 20, 2)
        or not np.isfinite(plans).all()
        or abs(plans).max() > 1.2
    ):
        raise ValueError("expected seven 2-second proposals")
    left, right = plans.astype(float).transpose(2, 0, 1)
    velocity = np.stack(
        ((left + right) / 2, np.zeros_like(left), (right - left) / TRACK), -1
    )
    return integrate(velocity).astype("<f4"), velocity.astype("<f4")


def compress_map(field):
    """12 x 13 cells of 20 cm each. Preserve height and support separately."""
    h, w = field.reshape(2, 12, 4, 13, 4)
    mass = w.sum((1, 3))
    z = np.clip(10 * h, -2, 2)
    return np.stack(
        (
            np.divide(
                (z * w).sum((1, 3)), mass, out=np.zeros_like(mass), where=mass > 0
            ),
            (z * np.minimum(1, 3 * w)).max((1, 3)),
            mass / 16,
        )
    ).astype("<f4")


def images(video):
    if video.dtype != np.uint8 or video.shape != (4, 60, 96, 3):
        raise ValueError("expected four historical left camera frames")
    return np.rint(video.reshape(4, 15, 4, 24, 4, 3).mean((2, 4))).astype("u1")


@dataclass(frozen=True)
class Reader:
    planner: evidence.Planner
    screen: predict.Model

    @classmethod
    def load(cls, root, *, native=True):
        root = Path(root)
        planner = evidence.Planner.load(
            root / "dynmodels/adaptive", root / "vmodels/paired", native=native
        )
        screen = predict.Model.load(
            root / "contacts-models/paired", "paired", context=CONTEXT
        )
        if (
            planner.motion.identity,
            planner.wheel.identity,
            screen.identity,
        ) != REFERENCE:
            raise ValueError("unexpected motion or contact reference")
        return cls(planner, screen)

    def inspect(self, *, video, disparity, past, gyro, plans, encoder=None):
        """Build features in supplied order, with no action index input.

        Missing encoders disable all encoder-dependent priors and all
        encoder-dependent path sampling. The separate readout of contact
        features on the rigid path is a diagnostic in this mode.
        """
        if (
            disparity.shape != SHAPE
            or disparity.dtype != np.uint16
            or past.shape != (20, 2)
            or gyro.shape != (20,)
        ):
            raise ValueError("sensor input")
        raw = images(video)
        simple, twist = rigid(plans)
        absent = encoder is None
        rates = np.zeros((20, 6), np.float32) if absent else encoder
        h = History(past[None], rates[None], gyro[None])
        h.validate()
        if absent:
            plane = self.planner.backend.project(disparity)
            base = paired = simple
            expected = np.zeros_like(simple[..., 0])
            wheel = np.zeros_like(simple[..., 0])
        else:
            frame = Observer.capture(
                self.planner.motion, h, disparity, backend=self.planner.backend
            )
            plane = frame.terrain
            motion = frame.inputs(plans)
            choice = self.planner.wheel.predict(motion)
            base = motion.baseline
            paired = choice.path.astype("<f4")
            expected = choice.tilt.astype("<f4")
            twist = motion.dynamics[:, :, 2:5]
            wheel = motion.dynamics[:, :, 5:7].mean(-1)
        values = evidence.encode(
            plane.field, plans, base, twist, paired[:, -1], not plane.reason
        )
        # No ground-truth encoder travel is used, even as a residual prior.
        prior_error = (
            np.cumsum((wheel - twist[..., 0]) * 0.1, axis=1) if not absent else wheel
        )
        return dict(
            camera=raw,
            history=np.column_stack((past, gyro, rates)).astype("<f4"),
            terrain=compress_map(plane.field),
            timeline=values.timeline.astype("<f2"),
            plans=plans.astype("<f4"),
            rigid=simple,
            adaptive=base,
            paired=paired,
            slip_prior=prior_error.astype("<f4"),
            tilt_prior=expected,
            support=values.supported,
            link=values.scores[:, 0],
            risk=self.screen.predict(values),
        )
