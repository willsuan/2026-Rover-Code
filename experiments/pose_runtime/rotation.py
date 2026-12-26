"""Retain the exact integral prefix while discarding unused image tails."""

from __future__ import annotations
from dataclasses import dataclass
from math import ceil
import cv2 as cv
import numpy as np
from optical_release import pose as P


def bounds():
    """Maximum sampled integral coordinate plus neighboring pixels, tile aligned."""
    high = np.max(np.array(P.TEMPLATE)[:, 2:4], axis=0)
    low = np.min(np.array(P.TEMPLATE)[:, :2], axis=0)
    if np.min(P.MID + 0.5 + low / P.RES - P.HALF) < 1:
        raise ValueError("template reaches a leading border")
    end = P.MID + 0.5 + high / P.RES + P.HALF
    return tuple(min(P.SIDE, 8 * ceil((v + 2) / 8)) for v in end)


PREFIX = bounds()
FLAGS = cv.INTER_LINEAR | cv.WARP_INVERSE_MAP


def transform(angle):
    axes = P.rotate(angle)
    return np.column_stack((axes, P.MID * (1 - axes.sum(axis=1))))


def rotate(signal, matrix):
    return cv.warpAffine(signal, matrix, PREFIX, flags=FLAGS)


def integral_score(aligned):
    """Preserve the reference addition order and floating-point precision."""
    integral = cv.integral(aligned, sdepth=cv.CV_32F)

    def window(x, y):
        return cv.getRectSubPix(
            integral,
            (P.BAND, P.BAND),
            (P.MID + 0.5 + x / P.RES, P.MID + 0.5 + y / P.RES),
        )

    scores = np.zeros((P.BAND, P.BAND), np.float32)
    for x0, y0, x1, y1, weight in P.TEMPLATE:
        scores += weight * (
            (window(x1, y1) - window(x1, y0)) - (window(x0, y1) - window(x0, y0))
        )
    return scores / P.MASS


@dataclass(frozen=True)
class Lookup:
    cells: np.ndarray
    fractions: np.ndarray

    def remap(self, signal):
        return cv.remap(signal, self.cells, self.fractions, cv.INTER_LINEAR)

    @property
    def bytes(self):
        return self.cells.nbytes + self.fractions.nbytes


def prepare(matrix, coordinates, probe):
    """Warp two coordinate ramps and a coverage plane without moving the origin.

    Interior samples give the actual subpixel coordinates directly. Fractional
    coverage at an image edge recovers the coordinate on its outer side. A
    failed probe disables just this angle and retains the original prefix path.
    """
    planes = cv.warpAffine(coordinates, matrix, PREFIX, flags=FLAGS)
    alpha = planes[:, :, 2]
    grid = np.ascontiguousarray(planes[:, :, :2])
    grid[alpha == 0.0] = -1000.0
    y, x = np.nonzero((alpha > 0) & (alpha < 1))
    if len(x):
        weight = alpha[y, x]
        border = grid[y, x] / weight[:, None]
        ideal = np.column_stack((x, y, np.ones_like(x))) @ matrix.T
        outside = np.maximum(-ideal, ideal - (P.SIDE - 1))
        axis = outside.argmax(1)
        ix = np.arange(len(x))
        border[ix, axis] = np.where(ideal[ix, axis] < 0, weight - 1, P.SIDE - weight)
        grid[y, x] = border
    cells, fractions = cv.convertMaps(grid, None, cv.CV_16SC2)
    cells.flags.writeable = False
    fractions.flags.writeable = False
    lookup = Lookup(cells, fractions)
    original = cv.warpAffine(probe, matrix, (P.SIDE, P.SIDE), flags=FLAGS)
    expected = original[: PREFIX[1], : PREFIX[0]].tobytes()
    if lookup.remap(probe).tobytes() != expected:
        return None
    return lookup


@dataclass(frozen=True)
class Bank:
    transforms: tuple[np.ndarray, ...]
    maps: tuple[Lookup | None, ...]

    @classmethod
    def build(cls, cache=True):
        transforms = tuple(transform(a) for a in P.ANGLES)
        if not cache:
            return cls(transforms, (None,) * len(transforms))
        u = np.arange(P.SIDE, dtype=np.float32)
        xy = np.stack(
            (*np.meshgrid(u, u), np.ones((P.SIDE, P.SIDE), np.float32)), axis=2
        )
        probe = np.random.default_rng(664281).standard_normal(
            (P.SIDE, P.SIDE), dtype=np.float32
        )
        return cls(transforms, tuple(prepare(m, xy, probe) for m in transforms))

    @property
    def bytes(self):
        return sum(m.nbytes for m in self.transforms) + sum(
            v.bytes for v in self.maps if v is not None
        )

    def coarse(self, signal):
        frames = []
        for m, entry in zip(self.transforms, self.maps, strict=True):
            aligned = rotate(signal, m) if entry is None else entry.remap(signal)
            frames.append(integral_score(aligned))
        return np.stack(frames)

    @staticmethod
    def fine(signal, angles):
        return np.stack([integral_score(rotate(signal, transform(a))) for a in angles])
