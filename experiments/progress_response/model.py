"""Portable causal model of progress loss and its position-error scale."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import io
import numpy as np
from rover_replay.records import canonical, parse, digest
from response_study.predict import dense, sequence, sigmoid
from . import features as F


def schema():
    k = F.HIDDEN
    shapes = {}
    for suffix, width in (("ih", F.WIDTH), ("hh", k)):
        shapes["past.weight_" + suffix + "_l0"] = (3 * k, width)
        shapes["past.bias_" + suffix + "_l0"] = (3 * k,)
    for layer, inp, out in (
        ("start", k, 1),
        ("history", k, k),
        ("offer", F.PLAN, k),
        ("output", k, 3),
    ):
        shapes[layer + ".weight"] = (out, inp)
        shapes[layer + ".bias"] = (out,)
    return shapes


def check(weights):
    shapes = schema()
    if set(weights) != set(shapes):
        raise ValueError("missing parameters")
    for k, shape in shapes.items():
        a = weights[k]
        if (
            a.dtype != np.float32
            or a.shape != shape
            or not np.isfinite(a).all()
            or np.max(abs(a)) > 100
        ):
            raise ValueError("wrong progress parameter")
        a.flags.writeable = False


def memory(start, level, retention):
    """Two-state recurrence with enter=(1-r)*level, exit=(1-r)*(1-level)."""
    if (
        level.ndim != 2
        or level.shape != retention.shape
        or start.shape != (len(level),)
    ):
        raise ValueError("transition shape")
    state = start
    out = []
    for target, keep in zip(level.T, retention.T, strict=True):
        state = keep * state + (1.0 - keep) * target
        out.append(state)
    return np.stack(out, 1)


def scale(logits):
    t = 0.1 * np.arange(1, 1 + logits.shape[1], dtype="f4")
    return 0.002 + t[None] * (0.003 + 0.2 * np.logaddexp(0.0, logits))


@dataclass(frozen=True)
class Context:
    model: Model
    history: np.ndarray
    initial: np.ndarray
    hidden: np.ndarray

    def apply(self, plan, prior):
        """Apply after computing the frozen model's twist for this same proposal."""
        x = F.proposals(self.history, plan, prior)
        w = self.model.weights
        h = dense(w, "offer", x) + self.hidden[:, None, :]
        z = dense(w, "output", h * sigmoid(h))
        level, keep, logits = np.moveaxis(z, -1, 0)
        attenuation = sigmoid(level)
        if self.model.kind != "direct":
            start = np.broadcast_to(self.initial, (len(z),))
            attenuation = memory(start, attenuation, sigmoid(keep))
        width = scale(logits)
        if not np.isfinite(width).all() or not np.all(width > 0):
            raise ValueError("invalid uncertainty")
        return F.Forecast(attenuation, width, F.correct(prior, attenuation))


@dataclass(frozen=True)
class Model:
    kind: str
    weights: dict
    key: str = ""

    def __post_init__(self):
        if self.kind not in F.TYPES:
            raise ValueError("unknown progress model")
        check(self.weights)

    def condition(self, history):
        x = F.masked(history, self.kind)
        h = sequence(
            self.weights, "past", x, np.zeros((len(x), F.HIDDEN), "f4"), last=True
        )
        initial = sigmoid(dense(self.weights, "start", h)[:, 0])
        hidden = dense(self.weights, "history", h)
        return Context(self, x, initial, hidden)

    @classmethod
    def load(cls, root, kind, seed, *, pilot=False, keys=None):
        if kind not in F.TYPES or seed not in F.SEEDS:
            raise ValueError("unknown fitted model")
        path = root / kind / str(seed)
        raw = (path / "model.json").read_bytes()
        doc = parse(raw)
        payload = (path / "weights.npz").read_bytes()
        curve = (path / "epochs.json").read_bytes()
        if (
            doc["format"] != "progress-model-1"
            or doc["scope"] != "synthetic"
            or doc["kind"] != kind
            or doc["recipe"]["seed"] != seed
            or doc["pilot"] is not pilot
            or canonical(doc) + b"\n" != raw
            or doc["weights"] != digest(payload)
            or doc["history"] != digest(curve)
            or doc["code"]["model"] != digest(Path(__file__).read_bytes())
            or doc["code"]["features"] != digest(Path(F.__file__).read_bytes())
            or min(parse(curve), key=lambda r: r["metric"]) != doc["best"]
            or (keys is not None and keys != doc["inputs"])
        ):
            raise ValueError("different fitted motion model")
        with np.load(io.BytesIO(payload), allow_pickle=False) as f:
            if len(f.files) != len(set(f.files)):
                raise ValueError("repeated weight")
            return cls(kind, dict(f), digest(raw))
