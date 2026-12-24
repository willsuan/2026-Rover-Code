"""Calibrated hazard maps. These are vetoes, never executable proposals."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import math
import numpy as np
from low_obstacles import screen as base
from rover_replay.records import canonical, digest, parse
from . import measure as M, model

METHODS = ("temporal", *model.VARIANTS)


def code():
    return {
        **model.identity(),
        "screen": digest(Path(__file__).read_bytes()),
        "order": digest(Path(base.__file__).read_bytes()),
    }


def maps(nets, features):
    if (
        set(nets) != set(model.VARIANTS)
        or features.shape != M.LAYOUT
        or features.dtype != np.float16
    ):
        raise ValueError("missing temporal features")
    values = {"temporal": M.statistic(features)}
    for k, net in nets.items():
        if k != net.variant:
            raise ValueError("unmatched input type")
        values[k] = net(features[None])[0]
    if any(
        x.shape != M.REGION.shape or not np.isfinite(x).all() for x in values.values()
    ):
        raise ValueError("invalid occupancy field")
    return values


@dataclass(frozen=True)
class Observation:
    basis: M.G.Basis
    active: dict

    def __post_init__(self):
        if set(self.active) != set(METHODS) or any(
            x.shape != M.REGION.shape or x.dtype != bool or x[~M.REGION].any()
            for x in self.active.values()
        ):
            raise ValueError("invalid hazard map")

    def obstacles(self, k):
        flag = self.active[k]
        return np.column_stack(self.basis.table(M.G.X[flag], M.G.Y[flag]))

    def veto(self, k, reading):
        mask = M.G.mask(self.basis, reading)
        if not np.any(mask & M.REGION):
            raise ValueError("unobserved finger strip")
        return bool(np.any(self.active[k] & mask))


def detect(values, thresholds):
    if set(values) != set(METHODS) or set(thresholds) != set(METHODS):
        raise ValueError("incomplete field")
    out = {}
    for k in METHODS:
        if (
            type(thresholds[k]) is not float
            or not math.isfinite(thresholds[k])
            or values[k].shape != M.REGION.shape
            or not np.isfinite(values[k]).all()
        ):
            raise ValueError("uncalibrated surface reader")
        out[k] = (values[k] > thresholds[k]) & M.REGION
    return out


@dataclass(frozen=True)
class Screen:
    thresholds: dict
    nets: dict
    key: str
    height_key: str

    def observe(self, pair, rgb, z):
        basis, x = M.measure(pair, rgb, z)
        return Observation(basis, detect(maps(self.nets, x), self.thresholds))

    @classmethod
    def load(cls, folder, path, base_rule, *, pilot=False, expected=None):
        raw = path.read_bytes()
        doc = parse(raw)
        if (
            raw != canonical(doc) + b"\n"
            or doc["format"] != "surface-cuts-1"
            or doc["scope"] != "synthetic"
            or doc["pilot"] is not pilot
            or doc["earlier"] != base_rule.key
            or not base_rule.key
            or base_rule.height is None
            or doc["reader"] != code()
            or doc["tail"] != 0.05
            or set(doc["models"]) != set(model.VARIANTS)
            or expected is not None
            and digest(raw) != expected
        ):
            raise ValueError("different surface comparison")
        detect(dict.fromkeys(METHODS, M.G.X), doc["thresholds"])
        nets = {}
        for k in model.VARIANTS:
            net = model.Reader.load(folder, k, pilot=pilot, keys=doc["inputs"])
            if net.key != doc["models"][k]:
                raise ValueError("different fitted reader")
            nets[k] = net
        return cls(doc["thresholds"], nets, digest(raw), base_rule.key)
