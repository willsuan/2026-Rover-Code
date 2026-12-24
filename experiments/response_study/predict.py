"""Portable numerical inference for the paired-view recurrent response model."""

from __future__ import annotations
from dataclasses import dataclass
import io
from pathlib import Path
import zipfile

import numpy as np

from rover_dynamics.motion import integrate
from rover_dynamics.predict import affine
from rover_replay.records import canonical, digest, parse
from . import encoding as e


def shape(width):
    if type(width) is not int or not 8 <= width <= 128:
        raise ValueError("invalid recurrent width")
    w = width
    result = {}
    for label, inputs in (
        ("read", e.HISTORY_WIDTH),
        ("transition", w + e.FUTURE_WIDTH),
    ):
        result[label + ".weight_ih_l0"] = (3 * w, inputs)
        result[label + ".weight_hh_l0"] = (3 * w, w)
        result[label + ".bias_ih_l0"] = (3 * w,)
        result[label + ".bias_hh_l0"] = (3 * w,)
    for label, out, inputs in (
        ("project", w, w + e.STATS_WIDTH),
        ("head.0", w, w + e.FUTURE_WIDTH),
        ("head.2", e.HEAD_WIDTH, w),
    ):
        result[label + ".weight"] = (out, inputs)
        result[label + ".bias"] = (out,)
    return result


def sigmoid(x):
    return 0.5 + 0.5 * np.tanh(0.5 * x)


def dense(weights, layer, x):
    return affine(x, weights[layer + ".weight"], weights[layer + ".bias"])


def sequence(weights, layer, x, h, *, last=False):
    """Reset/update/new gate order is the PyTorch GRU convention."""
    drive = affine(x, weights[layer + ".weight_ih_l0"], weights[layer + ".bias_ih_l0"])
    w = h.shape[1]
    matrix = weights[layer + ".weight_hh_l0"]
    bias = weights[layer + ".bias_hh_l0"]
    if not last:
        result = np.empty((len(h), x.shape[1], w), np.float32)
    for t in range(x.shape[1]):
        a = drive[:, t]
        b = affine(h, matrix, bias)
        gates = sigmoid(a[:, : 2 * w] + b[:, : 2 * w])
        proposal = np.tanh(a[:, 2 * w :] + gates[:, :w] * b[:, 2 * w :])
        h = proposal + gates[:, w:] * (h - proposal)
        if not last:
            result[:, t] = h
    return h if last else result


@dataclass(frozen=True)
class Prediction:
    path: np.ndarray
    fields: np.ndarray

    @property
    def measured(self):
        return self.fields[:, :, :3]

    @property
    def twist(self):
        return self.fields[:, :, 3:]


@dataclass(frozen=True)
class Context:
    state: np.ndarray
    model: Model
    estimated: object
    observations: np.ndarray

    def predict(self, plan):
        if (
            plan.ndim != 3
            or len(self.state) not in (1, len(plan))
            or not 1 <= len(plan) <= 1024
        ):
            raise ValueError("candidate count")
        x, prior = e.proposed(plan, self.estimated)
        n, t = plan.shape[:2]
        model = self.model
        z = np.broadcast_to(self.state, (n, 2, model.width)).reshape(n * 2, model.width)
        features = np.stack((x, e.reflect_plan(x)), axis=1).reshape(2 * n, t, -1)
        inputs = np.concatenate(
            (features, np.broadcast_to(z[:, None, :], (2 * n, t, model.width))), axis=-1
        )
        y = sequence(model.weights, "transition", inputs, z)
        y = dense(model.weights, "head.0", np.concatenate((y, features), axis=2))
        y = dense(model.weights, "head.2", y * sigmoid(y)).reshape(
            n, 2, t, e.HEAD_WIDTH
        )
        a, b = y[:, 0], y[:, 1]
        d = 0.5 * (a - b)
        residual = np.stack(
            (
                a[:, :, 0],
                b[:, :, 0],
                d[:, :, 1],
                0.5 * (a[:, :, 2] + b[:, :, 2]),
                d[:, :, 3],
                d[:, :, 4],
            ),
            axis=2,
        )
        fields = prior + residual * e.scales(model.kind) * e.activity(
            self.observations, x
        )
        if not np.isfinite(fields).all():
            raise ValueError("non-finite response forecast")
        return Prediction(integrate(fields[:, :, 3:]), fields)


@dataclass(frozen=True)
class Model:
    kind: str
    width: int
    weights: dict[str, np.ndarray]
    identity: str

    def __post_init__(self):
        layout = shape(self.width)
        if (
            self.kind not in e.KINDS
            or set(self.weights) != set(layout)
            or any(
                a.dtype != np.float32
                or a.shape != layout[name]
                or not np.isfinite(a).all()
                or np.max(abs(a)) > 100
                for name, a in self.weights.items()
            )
        ):
            raise ValueError("response model parameters")
        for a in self.weights.values():
            a.flags.writeable = False

    def condition(self, history):
        obs, stats, context = e.state(history, self.kind)
        n = len(obs)
        if n > 512:
            raise ValueError("at most 512 histories at once")
        x = np.stack((obs, e.reflect_history(obs)), axis=1).reshape(2 * n, 20, -1)
        z = np.stack((stats, e.reflect_metadata(stats)), axis=1).reshape(2 * n, -1)
        h = sequence(
            self.weights,
            "read",
            x,
            np.zeros((2 * n, self.width), np.float32),
            last=True,
        )
        init = np.tanh(dense(self.weights, "project", np.column_stack((h, z))))
        return Context(init.reshape(n, 2, -1), self, context, obs)

    def predict(self, query):
        query.validate()
        return self.condition(query.history).predict(query.plan)

    @classmethod
    def load(cls, folder, *, expected=None):
        folder = Path(folder)
        raw = (folder / "model.json").read_bytes()
        info = parse(raw)
        if (
            info["format"] != "rolling-response-1"
            or info["scope"] != "synthetic"
            or sorted(info["data"]) != ["dev", "fit"]
            or info["data"]["fit"] == info["data"]["dev"]
            or canonical(info) + b"\n" != raw
            or (expected is not None and digest(raw) != expected)
        ):
            raise ValueError("response manifest")
        cfg = info["config"]
        dims = shape(cfg["width"])
        source = folder / "parameters.npz"
        if source.stat().st_size > 2_500_000:
            raise ValueError("oversized response weights")
        blob = source.read_bytes()
        if info["sha256"] != digest(blob):
            raise ValueError("response weight identity")
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            if sorted(z.namelist()) != sorted(k + ".npy" for k in dims) or any(
                i.file_size > 300000 for i in z.infolist()
            ):
                raise ValueError("response archive")
        with np.load(io.BytesIO(blob), allow_pickle=False) as z:
            weights = dict(z)
        return cls(cfg["kind"], cfg["width"], weights, digest(raw))
