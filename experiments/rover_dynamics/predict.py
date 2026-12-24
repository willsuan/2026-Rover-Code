"""Portable NumPy replay of a fitted local system model, without PyTorch."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import io

import numpy as np

from rover_replay.records import digest, parse
from .features import controls
from .motion import integrate
from .response import Estimate, Identified, Population
from .observations import Query, History, PAST


def affine(x, w, b):
    y = np.dot(x.reshape(-1, x.shape[-1]), w.T)
    y += b
    return y.reshape(*x.shape[:-1], w.shape[0])


def residual(weights, x):
    y = x
    for i in (0, 2, 4):
        y = affine(y, weights[f"{i}.weight"], weights[f"{i}.bias"])
        if i != 4:
            y *= 0.5 + 0.5 * np.tanh(0.5 * y)
    return y


@dataclass(frozen=True)
class Context:
    local: Identified
    weights: dict[str, np.ndarray]

    def predict(self, plan):
        """A single history can be reused for a batch of alternative plans."""
        x = controls(self.local.prefix, plan)
        coeff = self.local.coefficients
        if len(coeff) == 1:
            base = np.einsum("ntp,po->nto", x, coeff[0])
        else:
            base = np.einsum("ntp,npo->nto", x, coeff)
        if self.weights:
            z = self.local.context
            repeated = np.broadcast_to(z[:, None, :], (*x.shape[:2], z.shape[1]))
            features = np.concatenate([x, base, repeated], axis=2, dtype=np.float32)
            gate = np.minimum(1.0, 4 * np.max(abs(x), axis=2, keepdims=True))
            base += 0.1 * gate * residual(self.weights, features)
        if not np.isfinite(base).all():
            raise ValueError("non-finite motion estimate")
        twist = base[:, :, 3:]
        return Estimate(
            integrate(twist),
            twist,
            base[:, :, :3],
            self.local.context,
            self.local.residual,
        )


def shapes(kind, width, rank, p):
    if (
        kind not in ("blind", "linear", "fixed", "adaptive")
        or type(width) is not int
        or not 8 <= width <= 256
        or type(p) is not int
        or type(rank) is not int
        or not 1 <= rank <= 6 * p
        or not 2 <= p < 2 * PAST
        or p % 2
    ):
        raise ValueError("model dimensions or variant")
    expected = {"mean": (p, 6), "basis": (p, 6, rank), "scale": (3,)}
    if kind != "linear":
        for i, (before, after) in enumerate(
            [(p + 6 + rank, width), (width, width), (width, 6)]
        ):
            expected[f"{2 * i}.weight"] = (after, before)
            expected[f"{2 * i}.bias"] = (after,)
    return expected


@dataclass(frozen=True)
class Model:
    kind: str
    response: Population
    weights: dict[str, np.ndarray]
    identity: str

    @classmethod
    def from_state(cls, kind, width, rank, p, state, identity="in-memory"):
        expected = shapes(kind, width, rank, p)
        if (
            sorted(state) != sorted(expected)
            or any(
                value.shape != expected[key]
                or value.dtype != np.float32
                or not np.isfinite(value).all()
                or np.max(abs(value)) > 1e5
                for key, value in state.items()
            )
            or np.min(state["scale"]) <= 1e-6
        ):
            raise ValueError("invalid local model arrays")
        population = Population(
            state["mean"].astype(float),
            state["basis"].astype(float),
            0.5 / state["scale"].astype(float),
        )
        population.validate()
        weights = {k: w.copy() for k, w in state.items() if "." in k}
        return cls(kind, population, weights, identity)

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        raw = (folder / "model.json").read_bytes()
        meta = parse(raw)
        blob = (folder / "weights.npz").read_bytes()
        if (
            meta["format"] != "local-response-1"
            or meta["scope"] != "simulated-mobility"
            or meta["weights"] != digest(blob)
            or meta["inputs"] != "history-encoder-yaw-100ms"
            or set(meta["data"]) != {"fit", "dev"}
        ):
            raise ValueError("local model manifest")
        recipe = meta["recipe"]
        expected = shapes(recipe["kind"], recipe["width"], meta["rank"], meta["p"])
        with np.load(io.BytesIO(blob), allow_pickle=False) as z:
            if sorted(z.files) != sorted(expected):
                raise ValueError("local model layout")
            arrays = {k: z[k] for k in expected}
        return cls.from_state(
            recipe["kind"],
            recipe["width"],
            meta["rank"],
            meta["p"],
            arrays,
            digest(raw),
        )

    def condition(self, h: History):
        identified = self.response.condition(h, adapt=self.kind != "blind")
        return Context(identified, self.weights)

    def predict(self, q: Query):
        return self.condition(q.history).predict(q.plan)
