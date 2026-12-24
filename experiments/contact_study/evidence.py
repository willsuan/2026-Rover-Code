"""Observe links and tires along predicted paths, without scene or contact data."""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from rover_dynamics.observations import History
from rover_dynamics.predict import Model as Motion
from rover_dynamics.snapshot import read
from terrain_forecast.observer import NumPy, Observer
from terrain_forecast.predict import Model as Wheel
from terrain_forecast.tracks import sample

AXIAL = (-0.07, 0.0, 0.07)
LATERAL = (-0.09, -0.045, 0, 0.045, 0.09, 0.135, 0.18)
FEATURES = 2 * len(AXIAL) * len(LATERAL) + 8
SUMMARY = (
    "link_peak",
    "tire_peak",
    "difference",
    "clearance",
    "duration_80",
    "duration_100",
    "duration_120",
    "link_area",
    "missing",
    "surface_sigma",
    "front_peak",
    "left_right_difference",
    "reach",
    "bend",
    "speed",
    "variation",
)
MIN_SEEN = 0.20


@lru_cache(maxsize=1)
def front():
    """Nominal x/y of the low front suspension capsule ends, in base axes."""
    links = read()["links"]
    centers = []
    for side in ("left", "right"):
        rocker = np.array(links[f"rocker_{side}"]["xyz"])
        bogie = rocker + links[f"bogie_{side}"]["xyz"]
        hub = bogie + links[f"wheel_front_{side}"]["xyz"]
        # In scene.py the capsule stops directly inboard of the hub.
        centers.append([hub[0], bogie[1]])
    centers = np.asarray(centers, dtype=np.float32)
    centers.flags.writeable = False
    return centers


def stencil(field, path):
    """Shared orientations. Positive local lateral displacement points outboard."""
    if path.shape != (len(path), 20, 3) or not len(path) or not np.isfinite(path).all():
        raise ValueError("link trajectory")
    u = (
        front()[None, None, :, 0, None, None]
        + np.asarray(AXIAL, np.float32)[None, None, None, :, None]
    )
    v = front()[None, None, :, 1, None, None] + np.array([1, -1], np.float32)[
        None, None, :, None, None
    ] * np.asarray(LATERAL, np.float32)
    x, y, yaw = [v0[:, :, None, None, None] for v0 in np.moveaxis(path, -1, 0)]
    c, s = np.cos(yaw), np.sin(yaw)
    px = x + c * u - s * v
    py = y + s * u + c * v
    return sample(field[None], px, py), px[:, :, :, 1, 2]


def pool(patches, px, path, plans):
    """Fixed geometric summaries for the simple veto and logistic comparator."""
    h = np.clip(patches[..., 0] * 10, -2, 2)
    w = patches[..., 1]
    # Three of nine elevated locations at a longitudinal station are
    # required to sustain the geometric maximum. Preserve missing separately.
    high = np.maximum(h, 0) * np.minimum(1, w * 3)

    def peak(a):
        z = a.reshape(*a.shape[:3], -1)
        return np.partition(z, -3, axis=-1)[..., -3]

    link = peak(high[:, :, :, :, 1:4])
    tire = peak(high[:, :, :, :, 4:])
    band = (px >= 0.82) & (px <= 1.62)
    hit = (w[:, :, :, :, 1:6] > 0).mean(axis=(-2, -1))
    coverage = np.divide((hit * band).sum(1), np.maximum(1, band.sum(1))).min(1)
    positive = link > 0.8

    def mean(v):
        return v.mean((1, 2))

    def top(v):
        return v.max((1, 2))

    difference = link - tire
    valid = w > 0
    count = np.maximum(1, valid.sum((1, 2, 3, 4)))
    spread = np.sqrt((np.minimum(abs(h), 0.4) ** 2 * valid).sum((1, 2, 3, 4)) / count)
    block = np.column_stack(
        (
            top(link),
            top(tire),
            top(difference),
            top(link - 0.55 * tire),
            mean(positive),
            mean(link > 1.0),
            mean(link > 1.2),
            mean(link),
            1 - coverage,
            spread,
            high.max((1, 2, 3, 4)),
            np.abs(link[:, :, 0] - link[:, :, 1]).max(1),
            path[:, -1, 0],
            np.abs(path[:, :, 2]).max(1),
            plans.mean((1, 2)),
            np.abs(plans[:, :, 0] - plans[:, :, 1]).mean(1),
        )
    ).astype(np.float32)
    return block, coverage.astype(np.float32)


@dataclass(frozen=True)
class Inputs:
    timeline: np.ndarray  # candidate, interval, side, local features
    scores: np.ndarray  # hand-designed covariates including link height
    endpoints: np.ndarray  # independent paired-model forecast for ranking
    coverage: np.ndarray  # worst front-side support over the study band
    observed: bool

    @property
    def supported(self):
        return self.observed & (self.coverage >= MIN_SEEN)

    def validate(self):
        if not isinstance(self.timeline, np.ndarray) or self.timeline.ndim != 4:
            raise ValueError("contact timeline")
        n = len(self.timeline)
        fields = (
            (self.timeline, (n, 20, 2, FEATURES)),
            (self.scores, (n, len(SUMMARY))),
            (self.endpoints, (n, 3)),
            (self.coverage, (n,)),
        )
        if (
            type(self.observed) is not bool
            or not 1 <= n <= 256
            or any(
                not isinstance(a, np.ndarray)
                or a.shape != shape
                or a.dtype != np.float32
                or not np.isfinite(a).all()
                for a, shape in fields
            )
            or np.any((self.coverage < 0) | (self.coverage > 1))
            or np.max(abs(self.timeline)) > 10
            or np.max(abs(self.scores)) > 10
            or np.max(abs(self.endpoints)) > 20
            or (not self.observed and np.any(self.coverage))
        ):
            raise ValueError("contact predictor observations")
        return self


def encode(field, plans, prior, twist, endpoint, available):
    patches, px = stencil(field, prior)
    values, coverage = pool(patches, px, prior, plans)
    # Keep every weight. A height set to zero cannot imply measured ground.
    features = patches.copy()
    features[..., 0] = np.clip(features[..., 0] * 10, -2, 2) * np.minimum(
        features[..., 1] * 3, 1
    )
    sides = []
    for i, sign in enumerate((1, -1)):
        sides.append(
            np.stack(
                (
                    plans[:, :, i],
                    plans[:, :, 1 - i],
                    twist[:, :, 0],
                    twist[:, :, 1] * sign,
                    twist[:, :, 2] * sign,
                    prior[:, :, 0],
                    prior[:, :, 1] * sign,
                    prior[:, :, 2] * sign,
                ),
                axis=-1,
            )
        )
    extra = np.stack(sides, axis=2)
    x = np.concatenate(
        (features.reshape(len(plans), 20, 2, -1), extra), axis=-1, dtype=np.float32
    )
    return Inputs(
        x, values, endpoint.astype(np.float32), coverage, available
    ).validate()


@dataclass(frozen=True)
class Planner:
    motion: Motion
    wheel: Wheel
    backend: object

    @classmethod
    def load(cls, motion, paired, *, native=False):
        m = Motion.load(motion)
        w = Wheel.load(paired, base_model=m.identity)
        if not w.vision:
            raise ValueError("stereo ranker required")
        if native:
            from terrain_forecast.native import Native

            return cls(m, w, Native())
        return cls(m, w, NumPy)

    def inspect(self, history: History, disparity, plans):
        frame = Observer.capture(self.motion, history, disparity, backend=self.backend)
        x = frame.inputs(plans)
        choice = self.wheel.predict(x)
        return encode(
            frame.terrain.field,
            plans,
            x.baseline,
            x.dynamics[:, :, 2:5],
            choice.path[:, -1],
            not frame.terrain.reason,
        )
