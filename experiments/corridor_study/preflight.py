"""Plan a static departure survey using verified exposure records only."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from rover_replay.clock import Stamp
from rover_replay.records import digest, identifier
from rover_replay.stereo_burst import Exposure, Stream, Trigger, Witness, StationaryGate
from terrain_forecast import sensor, preview as grid
from hazard_map import features, analytic, predict

OPTICS = Stream(
    "fixture-stereo",
    "forward-placeholder-v1",
    "left_optical",
    *sensor.SHAPE,
    sensor.MULTIPLIER,
)


@dataclass(frozen=True)
class Map:
    preview: grid.Preview
    contour: np.ndarray | None
    estimated: np.ndarray | None
    score: np.ndarray | None


@dataclass(frozen=True)
class Mapper:
    method: str
    model: predict.Model | None = None
    rule: dict | None = None
    threshold: float | None = None
    elevation: float | None = None

    def __post_init__(self):
        if self.method not in ("fused", "tuned", *predict.ARCH):
            raise ValueError("unrecognized departure mapper")
        if (self.method == "tuned") != (self.rule is not None):
            raise ValueError("geometric rule")
        if (self.method in predict.ARCH) != (self.model is not None):
            raise ValueError("height weights")
        if self.model is not None and self.model.kind != self.method:
            raise ValueError("wrong surface estimator")
        if self.threshold is not None and (
            self.model is None or not 0 < self.threshold < 1
        ):
            raise ValueError("survey score threshold")
        if self.elevation is not None and (
            self.model is None or not 0.07 <= self.elevation <= 0.11
        ):
            raise ValueError("contour elevation")

    def observe(self, readouts):
        if self.method == "fused":
            return Map(grid.preview(features.reduction(readouts)[0]), None, None, None)
        patch = features.project(readouts)
        if patch.preview.reason:
            return Map(patch.preview, None, None, None)
        if self.method == "tuned":
            z = patch.channels[None].astype("f2")
            raised, height = analytic.apply(z, self.rule)
            return Map(patch.preview, raised[0], height[0], None)
        m = self.model.predict(patch)
        raised = m.raised if self.threshold is None else m.risk >= self.threshold
        if self.elevation is not None:
            raised = connected(raised, m.height, self.elevation)
        return Map(patch.preview, raised, m.height, m.risk)


class Recorder:
    """Fixture-side capture into two separate immutable records per trigger."""

    def __init__(self, session):
        self.session = identifier(session)
        self.gate = StationaryGate(session, OPTICS, 1, frames=features.FRAMES)
        self.packets = []
        self.index = []

    def trigger(self, seq):
        stamp = Stamp(1, seq * 20)
        return Trigger(self.session, OPTICS, seq, stamp, stamp)

    def capture(self, seq, frame, feedback):
        t = self.trigger(seq)
        witness = Witness(
            t,
            digest(frame.tobytes()),
            t.left,
            t.left.ms,
            tuple(map(float, feedback[:6])),
            float(feedback[6]),
            (0.0, 0.0),
        )
        self.index.append(witness)
        self.packets.append(Exposure.capture(t, frame, t.left.ms))

    def finish(self, mapper, seq):
        latest = self.trigger(seq)
        now = latest.left.ms
        try:
            burst = self.gate.take(self.packets, self.index, latest=latest, now_ms=now)
            readouts = burst.current(latest=latest, now_ms=now)
        except ValueError as error:
            return Map(
                grid.unknown("unmatched_stereo: " + str(error), 0), None, None, None
            )
        return mapper.observe(readouts)


def connected(raised, height, limit):
    """Retain an entire contour when its high points are coherent."""
    import cv2

    if (
        raised.shape != features.PLAN
        or raised.dtype != np.bool_
        or height.shape != raised.shape
        or not np.isfinite(height).all()
        or not 0.07 <= limit <= 0.11
    ):
        raise ValueError("invalid elevated region")
    n, labels = cv2.connectedComponents(raised.astype("u1"), connectivity=8)
    high = np.bincount(labels[raised & (height >= limit)], minlength=n)
    total = np.bincount(labels.ravel(), minlength=n)
    # Preserve the inferred boundary. Require three high sample centers
    # within each component, or all centers for a smaller component.
    keep = high >= np.minimum(3, total)
    keep[0] = False
    return keep[labels]
