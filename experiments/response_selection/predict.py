"""Lightweight causal mixing in body coordinates. No training library required."""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
import zipfile
import numpy as np

from rover_replay.records import canonical, digest, parse
from rover_dynamics.motion import integrate
from . import features, experts


@dataclass(frozen=True)
class Architecture:
    names: tuple[str, ...]
    channels: int
    width: int

    @property
    def output(self):
        return self.channels * len(self.names)

    @property
    def select(self):
        return [experts.NAMES.index(k) for k in self.names]

    @property
    def dimensions(self):
        w = self.width
        if w == 0:
            return {"output.bias": (self.output,)}
        n = features.WIDTH
        if w < 0:
            return {"output.weight": (self.output, n), "output.bias": (self.output,)}
        return {
            "first.weight": (w, n),
            "first.bias": (w,),
            "second.weight": (w, w),
            "second.bias": (w,),
            "output.weight": (self.output, w),
            "output.bias": (self.output,),
        }


DUO = ("previous", "hybrid")
VARIANTS = {
    "fixed": Architecture(experts.NAMES, 3, 0),
    "linear": Architecture(experts.NAMES, 3, -1),
    "duo": Architecture(DUO, 3, 32),
    "shared": Architecture(experts.NAMES, 1, 48),
    "vector": Architecture(experts.NAMES, 3, 48),
}


def combine(motion, weights):
    # Velocities belong to the moving body at the start of an interval.
    # Integrate a single motion model, never average two different headings.
    if (
        motion.ndim != 4
        or motion.shape[-1] != 3
        or weights.ndim != 3
        or weights.shape[0] not in (1, len(motion))
        or weights.shape[1:] != (motion.shape[1], 3)
        or not np.isfinite(motion).all()
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or np.max(abs(weights.sum(1) - 1.0)) > 1e-5
    ):
        raise ValueError("mixture coefficients")
    return np.einsum("netd,ned->ntd", motion, weights)


def silu(x):
    return x * (0.5 + 0.5 * np.tanh(0.5 * x))


@dataclass(frozen=True)
class Gate:
    kind: str
    weights: dict
    mean: np.ndarray
    scale: np.ndarray

    def __post_init__(self):
        if self.kind not in VARIANTS or set(self.weights) != set(self.arch.dimensions):
            raise ValueError("unknown selector or layers")
        expected = {
            "mean": (features.WIDTH,),
            "scale": (features.WIDTH,),
            **self.arch.dimensions,
        }
        for k, arr in dict(mean=self.mean, scale=self.scale, **self.weights).items():
            if (
                arr.shape != expected[k]
                or arr.dtype != np.dtype("f4")
                or not np.isfinite(arr).all()
                or np.max(abs(arr)) > 100
            ):
                raise ValueError("selector parameters")
            arr.flags.writeable = False
        if np.min(self.scale) < 1.0e-6:
            raise ValueError("selector normalization")

    @property
    def arch(self):
        return VARIANTS[self.kind]

    def probabilities(self, evidence):
        h = features.standardize(evidence, self.mean, self.scale)

        def dense(x, name):
            return x @ self.weights[name + ".weight"].T + self.weights[name + ".bias"]

        if self.arch.width > 0:
            h = silu(dense(h, "first"))
            h = silu(dense(h, "second"))
        if self.arch.width:
            logits = dense(h, "output")
        else:
            logits = np.broadcast_to(
                self.weights["output.bias"], (len(h), self.arch.output)
            )
        a = logits.reshape(len(h), len(self.arch.names), self.arch.channels).astype(
            float
        )
        z = np.exp(a - a.max(axis=1, keepdims=True))
        return np.broadcast_to(z / z.sum(axis=1, keepdims=True), (*z.shape[:2], 3))


def unpack(blob, kind):
    if kind not in VARIANTS or len(blob) > 256000:
        raise ValueError("selector archive size or variant")
    names = sorted(k + ".npy" for k in ("mean", "scale", *VARIANTS[kind].dimensions))
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        if sorted(z.namelist()) != names or any(
            i.file_size > 64000 for i in z.infolist()
        ):
            raise ValueError("selector archive layout")
    with np.load(io.BytesIO(blob), allow_pickle=False) as f:
        x = dict(f)
    mean, scale = x.pop("mean"), x.pop("scale")
    return Gate(kind, x, mean, scale)


def load_gate(folder):
    folder = Path(folder)
    raw = (folder / "model.json").read_bytes()
    info = parse(raw)
    path = folder / "parameters.npz"
    from . import cache

    if (
        info["format"] != "motion-selector-1"
        or info["scope"] != "synthetic"
        or canonical(info) + b"\n" != raw
        or info["predictor"] != digest(Path(__file__).read_bytes())
        or info["dependencies"] != cache.code()
        or path.stat().st_size > 256000
        or info["data"]["train"] == info["data"]["tune"]
        or set(info["models"]) != set(experts.NAMES)
    ):
        raise ValueError("selector provenance")
    blob = path.read_bytes()
    if digest(blob) != info["sha256"]:
        raise ValueError("selector weight identity")
    return unpack(blob, info["kind"]), info, digest(raw)


@dataclass(frozen=True)
class Prediction:
    path: np.ndarray
    twist: np.ndarray


@dataclass(frozen=True)
class Context:
    experts: experts.Context
    weights: np.ndarray

    def predict(self, plan):
        votes = self.experts.motions(plan)
        twist = combine(votes.twist, self.weights)
        return Prediction(integrate(twist), twist)


@dataclass(frozen=True)
class Model:
    gate: Gate
    specialists: dict
    identity: str

    def __post_init__(self):
        if tuple(self.specialists) != self.gate.arch.names:
            raise ValueError("incorrect specialists or order")

    @classmethod
    def load(cls, folder, prior, response, *, expected=None):
        gate, info, identity = load_gate(folder)
        fitted = experts.load(prior, response, gate.arch.names)
        if (expected is not None and expected != identity) or any(
            v.identity != info["models"][k] for k, v in fitted.items()
        ):
            raise ValueError("wrong selector or expert identity")
        return cls(gate, fitted, identity)

    def condition(self, history):
        ctx = experts.condition(history, self.specialists)
        return Context(ctx, self.gate.probabilities(ctx.observed))

    def predict(self, query):
        query.validate()
        return self.condition(query.history).predict(query.plan)
