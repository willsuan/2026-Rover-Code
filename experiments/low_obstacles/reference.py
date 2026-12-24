"""Synthetic scoring labels kept outside observation and selection code."""

from __future__ import annotations
from dataclasses import dataclass
import math

import numpy as np
from grip_depth import barriers, contact, scene
from . import geometry as G


@dataclass(frozen=True)
class Box:
    center: G.Basis
    half_x: float
    half_y: float

    def __post_init__(self):
        if (
            not np.isfinite(
                [
                    self.center.x,
                    self.center.y,
                    self.center.angle,
                    self.half_x,
                    self.half_y,
                ]
            ).all()
            or min(self.half_x, self.half_y) <= 0
        ):
            raise ValueError("invalid box")

    def covers(self, x, y):
        u, v = self.center.coordinates(x, y)
        return (np.abs(u) <= self.half_x) & (np.abs(v) <= self.half_y)

    def apart(self, other):
        x, y = self.center.coordinates(other.center.x, other.center.y)
        d = other.center.angle - self.center.angle
        c, s = abs(math.cos(d)), abs(math.sin(d))
        return (
            abs(x) > self.half_x + c * other.half_x + s * other.half_y + 1e-9
            or abs(y) > self.half_y + s * other.half_x + c * other.half_y + 1e-9
        )

    def overlaps(self, other):
        return not (self.apart(other) or other.apart(self))


def obstacles(item):
    if item.label != "pick":
        raise ValueError("only the simulated target is supported")
    truth = scene.make(item.seed, item.label, item.style)[1]
    center, yaw = contact.locate(
        scene.calibration(item.seed, item.style), truth.center, truth.axis
    )
    boxes = barriers.physical(center, yaw, item.obstacles())
    return tuple(
        Box(G.Basis(k.x, k.y, k.yaw), 0.5 * k.length, 0.5 * k.width) for k in boxes
    )


def target(boxes, frame):
    coverage = np.zeros(G.X.shape, np.uint8)
    if boxes:
        # Average over a 4 x 4 subcell grid. Each cell stores a numerator.
        for da in (-1.5, -0.5, 0.5, 1.5):
            for db in (-1.5, -0.5, 0.5, 1.5):
                x, y = frame.table(G.X + 0.001 * da, G.Y + 0.001 * db)
                coverage += np.logical_or.reduce([k.covers(x, y) for k in boxes])
    return coverage


def swept(frame):
    return tuple(
        Box(G.Basis(*frame.table(0, side * 0.028), frame.angle), 0.022, 0.015)
        for side in (-1, 1)
    )


def hit(boxes, frame):
    return any(b.overlaps(p) for p in swept(frame) for b in boxes)
