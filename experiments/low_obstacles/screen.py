"""Read a calibrated veto for one or more measured gripper corridors.

This file is independent of the fixture generator, synthetic labels and physics.
A score below threshold is never a standalone authorization to pick.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import math
import numpy as np
from rover_replay.records import digest, canonical, parse
from . import geometry as G, model as M

METHODS = ("height", "cnn", "combined")


def limit(values):
    """Upper order statistic for a 5% scene-level tail, without interpolation."""
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or not np.isfinite(a).all():
        raise ValueError("invalid calibration scores")
    rank = (19 * (len(a) + 1) + 19) // 20
    if rank > len(a):
        return None
    return float(np.partition(a, rank - 1)[rank - 1])


def parameters():
    return dict(
        network=digest(Path(M.__file__).read_bytes()),
        projection=digest(Path(G.__file__).read_bytes()),
        screen=digest(Path(__file__).read_bytes()),
    )


@dataclass(frozen=True)
class Scores:
    height: float
    cnn: float

    def __post_init__(self):
        if not np.isfinite([self.height, self.cnn]).all():
            raise ValueError("non-finite score")


@dataclass(frozen=True)
class Evidence:
    basis: G.Basis
    data: np.ndarray
    logits: np.ndarray

    def measure(self, reading):
        coords = (*reading.point[:2], reading.angle)
        if not np.isfinite(coords).all():
            raise ValueError("non-finite candidate")
        corners = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]) * [
            G.LIMITS[0],
            G.LIMITS[2],
        ]
        x, y = self.basis.coordinates(*G.Basis(*coords).table(*corners.T))
        if (
            np.max(abs(x)) > G.WIDTH * G.PITCH / 2
            or np.max(abs(y)) > G.HEIGHT * G.PITCH / 2
        ):
            raise ValueError("corridor outside the observed grid")
        area = G.mask(self.basis, reading)
        # Same score precision as the calibration archive.
        stat = float(np.float32(G.statistic(self.data, area)))
        return Scores(stat, float(self.logits[area].max()))


@dataclass(frozen=True)
class Rule:
    model: M.Model
    height: float | None
    cnn: float | None
    key: str = ""

    def __post_init__(self):
        for t in (self.height, self.cnn):
            if t is not None and (type(t) is not float or not math.isfinite(t)):
                raise ValueError("invalid threshold")

    def observe(self, pair):
        basis, data = G.measure(pair)
        return Evidence(basis, data, self.model(data[None])[0])

    def status(self, method, scores):
        if method not in METHODS:
            raise ValueError("unknown veto")
        if scores is None:
            return "unsupported"
        active = METHODS[:2] if method == "combined" else (method,)
        if any(getattr(self, k) is None for k in active):
            return "uncalibrated"
        if any(getattr(scores, k) > getattr(self, k) for k in active):
            return "veto"
        return "retained"

    @classmethod
    def load(cls, folder, path, *, pilot=False, expected=None):
        raw = path.read_bytes()
        d = parse(raw)
        if (
            d["format"] != "low-threshold-1"
            or d["scope"] != "synthetic"
            or d["pilot"] is not pilot
            or canonical(d) + b"\n" != raw
            or d["reader"] != parameters()
            or (expected is not None and expected != digest(raw))
            or d["selected"]
            != min(M.MODES, key=lambda k: d["models"][k]["best"]["loss"])
            or d["tail"] != 0.05
            or set(d["threshold"]) != set(METHODS[:2])
        ):
            raise ValueError("inconsistent threshold")
        model = M.Model.load(folder, d["selected"], pilot=pilot, keys=d["inputs"])
        if model.key != d["models"][model.mode]["digest"]:
            raise ValueError("different selected model")
        if not pilot and None in d["threshold"].values():
            raise ValueError("insufficient calibration")
        return cls(model, **d["threshold"], key=digest(raw))
