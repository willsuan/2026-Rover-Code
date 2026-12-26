"""Numeric inference for a small, ray-conditioned image filter."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rover_replay.records import canonical, digest, parse
from .rays import INPUT, LOCAL

KINDS = ("linear", "patch", "temporal")
WIDTH = 32
NEIGHBOURS = ("west", "east", "north", "south", "blur")
PAST = ("last_left", "last_right")


def dimensions(kind):
    if kind not in KINDS:
        raise ValueError("unknown mapping model")
    return len(LOCAL) if kind == "patch" else len(INPUT)


def taps(kind):
    columns = NEIGHBOURS + (PAST if kind == "temporal" else ())
    return [INPUT.index(name) for name in columns]


def shapes(kind):
    n = dimensions(kind)
    base = dict(center=(n,), spread=(n,))
    if kind == "linear":
        return dict(**base, affine=(n + 1, 2))
    k = 1 + len(taps(kind)) + 2  # centre and neighbour logits, bias, log error
    return dict(
        **base,
        w1=(n, WIDTH),
        b1=(WIDTH,),
        w2=(WIDTH, WIDTH),
        b2=(WIDTH,),
        w3=(WIDTH, k),
        b3=(k,),
    )


@dataclass(frozen=True)
class Estimate:
    intensity: np.ndarray
    scale: np.ndarray


@dataclass(frozen=True)
class Model:
    kind: str
    weights: dict

    def __post_init__(self):
        expected = shapes(self.kind)
        if (
            set(self.weights) != set(expected)
            or any(
                a.shape != expected[k]
                or a.dtype != np.float32
                or not np.isfinite(a).all()
                or np.any(np.abs(a) > 1e4)
                for k, a in self.weights.items()
            )
            or np.any(self.weights["spread"] < 1e-5)
        ):
            raise ValueError("invalid ray filter parameters")

    def export(self):
        return dict(
            kind=self.kind, weights={k: v.tolist() for k, v in self.weights.items()}
        )

    def predict(self, data):
        if (
            data.ndim != 2
            or data.shape[1] != len(INPUT)
            or data.dtype != np.float32
            or not np.isfinite(data).all()
        ):
            raise ValueError("invalid ray filter inputs")
        n = dimensions(self.kind)
        p = self.weights
        z = np.clip((data[:, :n] - p["center"]) / p["spread"], -6, 6)
        if self.kind == "linear":
            values = z @ p["affine"][:-1] + p["affine"][-1]
            shift = np.clip(values[:, 0], -60, 60)
            log_scale = values[:, 1]
        else:
            h = np.maximum(z @ p["w1"] + p["b1"], 0)
            h = np.maximum(h @ p["w2"] + p["b2"], 0)
            values = h @ p["w3"] + p["b3"]
            logits = values[:, :-2]
            prob = np.exp(logits - logits.max(axis=1, keepdims=True))
            prob /= prob.sum(axis=1, keepdims=True)
            shift = 12 * np.tanh(values[:, -2])
            for i, j in enumerate(taps(self.kind), 1):
                shift += prob[:, i] * data[:, j]
            log_scale = 1.8 + values[:, -1]
        return Estimate(
            np.clip(data[:, 0] + shift, 0, 255),
            np.exp(np.clip(log_scale, -0.7, 4.3)),
        )


def load(path):
    """Read a trusted numeric model bundle without deserializing executable objects."""
    if path.stat().st_size > 1_000_000:
        raise ValueError("oversize mapping model")
    raw = path.read_bytes()
    info = parse(raw)
    if (
        info.get("columns") != list(INPUT)
        or info.get("version") != 1
        or set(info.get("models", {})) != set(KINDS)
        or canonical(info) != raw
    ):
        raise ValueError("unexpected ray model schema")
    models = {}
    for name, item in info["models"].items():
        if item["kind"] != name:
            raise ValueError("mislabeled ray model")
        models[name] = Model(
            name, {k: np.asarray(v, np.float32) for k, v in item["weights"].items()}
        )
    return models, digest(raw)
