"""A small GRU velocity model with an optional fitted chassis response."""

from __future__ import annotations

from dataclasses import dataclass
from base64 import b64decode
from pathlib import Path

import numpy as np
from rover_replay.records import digest, parse, canonical
from response_study.predict import sequence, dense, sigmoid
from . import data as D, chassis as C

KINDS = ("blind", "direct", "residual")
SEEDS = (21737, 37171, 72931)
WIDTH = 24
START = 5
VARS = 14


def shape():
    w = WIDTH
    return {
        "init.weight": (w, START),
        "init.bias": (w,),
        "memory.weight_ih_l0": (3 * w, VARS),
        "memory.weight_hh_l0": (3 * w, w),
        "memory.bias_ih_l0": (3 * w,),
        "memory.bias_hh_l0": (3 * w,),
        "layer.weight": (w, w + VARS),
        "layer.bias": (w,),
        "out.weight": (3, w),
        "out.bias": (3,),
    }


def encode(q, chassis, kind):
    if kind not in KINDS or q.vehicle != chassis.vehicle:
        raise ValueError("response reader kind or vehicle")
    if kind == "blind":
        q = q.blind()
    r = q.robot
    n, t, _ = q.plan.shape
    v, w = C.demand(q)
    v, w = v / r.speed, w / r.turn
    s, spin = C.initial(q)
    wheels = np.clip(q.wheels.astype(float) / r.side, -1.5, 1.5)
    start = np.column_stack(
        [
            wheels,
            s / r.speed,
            spin / r.turn,
            (wheels[:, 1] - wheels[:, 0]) * r.side * r.radius / (r.width * r.turn),
        ]
    )
    direct = kind == "direct"
    anchor = np.zeros((n, t, 3)) if direct else chassis.velocity(q)
    normal = np.array([r.speed, r.speed, r.turn])
    physical = anchor / normal
    exposed = np.max(np.abs(start), axis=1)
    action = np.maximum(np.abs(v), np.abs(w))
    envelope = np.maximum.accumulate(np.maximum(exposed[:, None], action), axis=1)
    activity = np.minimum(1.0, 3.0 * envelope)
    correction = np.array([1.4, 0.45, 1.4] if direct else [0.55, 0.35, 0.65])
    amplitude = activity[..., None] * (normal * correction)
    coeff = np.arange(1, t + 1)[None, :]
    offered = np.clip(q.plan.astype(float) / r.side, -2.0, 2.0)
    signals = np.stack(
        [
            v,
            w,
            abs(v),
            abs(w),
            v - physical[..., 0],
            w - physical[..., 2],
            v * w,
            v.cumsum(axis=1) / coeff,
            w.cumsum(axis=1) / coeff,
        ],
        axis=2,
    )
    x = np.concatenate([offered, signals, physical], axis=2)
    return tuple(a.astype("f4", copy=False) for a in (start, x, anchor, amplitude))


def decode(item):
    schema = shape()
    if set(item) != set(schema):
        raise ValueError("response parameters")
    weights = {}
    for key, dims in schema.items():
        x = np.frombuffer(b64decode(item[key], validate=True), dtype="<f4").reshape(
            dims
        )
        D.check_array(x, dims)
        if np.max(abs(x)) > 20:
            raise ValueError("response weight range")
        weights[key] = x
    return weights


@dataclass(frozen=True)
class Network:
    base: C.Identified
    kind: str
    weights: dict

    def velocity(self, q):
        initial, features, anchor, amplitude = encode(q, self.base, self.kind)
        w = self.weights
        start = np.tanh(dense(w, "init", initial))
        context = sequence(w, "memory", features, start)
        h = dense(w, "layer", np.concatenate([context, features], axis=-1))
        raw = dense(w, "out", h * sigmoid(h))
        result = anchor + amplitude * np.tanh(raw)
        D.check_array(result, (*q.plan.shape[:2], 3))
        return result

    def predict(self, q):
        return C.integrate(self.velocity(q).astype(float))


def mean(models, q):
    if not models or len({(m.kind, m.base.vehicle) for m in models}) != 1:
        raise ValueError("model ensemble")
    return C.integrate(np.mean([m.velocity(q) for m in models], axis=0, dtype=float))


def path(root, vehicle, kind, seed):
    if vehicle not in D.FILES or kind not in KINDS or seed not in SEEDS:
        raise ValueError("unknown fit")
    return Path(root) / vehicle / kind / f"{seed}.json"


def load(root, model, kind, seed, key, pilot=False):
    file = path(root, model.vehicle, kind, seed)
    raw = file.read_bytes()
    info = parse(raw)
    if (
        canonical(info) + b"\n" != raw
        or info["format"] != "drive-response-1"
        or info["pilot"] is not pilot
        or info["seed"] != seed
        or info["kind"] != kind
        or info["base"] != model.document()
        or info["source"] != key
        or not 1 <= info["epoch"] <= len(info["history"])
    ):
        raise ValueError("different source or model")
    return Network(model, kind, decode(info["weights"])), digest(raw)
