"""NumPy inference for a small temporal diagnostic. No vehicle I/O."""

from __future__ import annotations

from dataclasses import dataclass, fields
import io
from pathlib import Path

import numpy as np

from rover_dynamics.predict import affine
from rover_replay.records import digest, parse
from .evidence import channels, statistics, odds, Checks, CHANNELS, LAGS
from .signals import PRIMARY

VARIANTS = ("pointwise", "temporal")
DILATIONS = (1, 2, 4)


def shape(width, kind):
    if type(width) is not int or not 8 <= width <= 128 or kind not in VARIANTS:
        raise ValueError("diagnostic architecture")
    state = dict()
    before = CHANNELS
    for i in range(len(DILATIONS)):
        state[f"filters.{i}.weight"] = (
            width,
            before * (3 if kind == "temporal" else 1),
        )
        state[f"filters.{i}.bias"] = (width,)
        before = width
    state.update(
        {
            "head.0.weight": (width, 2 * width),
            "head.0.bias": (width,),
            "head.2.weight": (len(PRIMARY), width),
            "head.2.bias": (len(PRIMARY),),
        }
    )
    return state


def context(x, dilation):
    """Previous, current and later samples, all within the observed history."""
    n, t, c = x.shape
    z = np.zeros((n, t, c * 3), dtype=x.dtype)
    z[:, dilation:, :c] = x[:, :-dilation]
    z[:, :, c : 2 * c] = x
    z[:, :-dilation, 2 * c :] = x[:, dilation:]
    return z


def activate(x):
    return x * (0.5 + 0.5 * np.tanh(0.5 * x))


@dataclass(frozen=True)
class Detector:
    kind: str
    width: int
    state: dict[str, np.ndarray]

    def __post_init__(self):
        expected = shape(self.width, self.kind)
        if sorted(expected) != sorted(self.state) or any(
            v.shape != expected[k]
            or v.dtype != np.float32
            or not np.isfinite(v).all()
            or np.max(abs(v)) > 100
            for k, v in self.state.items()
        ):
            raise ValueError("diagnostic weights")

    def logits(self, x):
        if (
            x.ndim != 3
            or not len(x)
            or x.shape[1:] != (20, CHANNELS)
            or not np.isfinite(x).all()
        ):
            raise ValueError("expected a two-second input")

        def layer(x, name):
            return affine(x, self.state[name + ".weight"], self.state[name + ".bias"])

        y = np.clip(x.astype("f4", copy=False), -12, 12)
        for i, d in enumerate(DILATIONS):
            inputs = context(y, d) if self.kind == "temporal" else y
            filtered = activate(layer(inputs, f"filters.{i}"))
            y = filtered if i == 0 else y + filtered
        pooled = np.concatenate([y.mean(1), y.max(1)], axis=1)
        return layer(activate(layer(pooled, "head.0")), "head.2")


@dataclass(frozen=True)
class Panel:
    filter: np.ndarray
    checks: Checks
    net: Detector
    identity: str

    def __post_init__(self):
        if (
            self.filter.shape != (2 * LAGS, 3)
            or self.filter.dtype != np.float32
            or not np.isfinite(self.filter).all()
            or np.max(abs(self.filter)) >= 10
        ):
            raise ValueError("invalid sensor filter")
        p = statistics(np.zeros((1, 20, CHANNELS))).shape[1]
        n = len(PRIMARY)
        for f, axis in zip(
            fields(Checks), [(6,), (p,), (p,), (n, p), (n, p, p), (n,)], strict=True
        ):
            a = getattr(self.checks, f.name)
            if a.shape != axis or a.dtype != np.float64 or not np.isfinite(a).all():
                raise ValueError("invalid statistical parameters")
        if self.checks.limits.min() <= 0 or self.checks.scale.min() <= 0:
            raise ValueError("invalid scales")

    def scores(self, h):
        x = channels(h, self.filter)
        classical = self.checks.scores(statistics(x))
        return {**classical, self.net.kind: odds(self.net.logits(x))}

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        raw = (folder / "model.json").read_bytes()
        info = parse(raw)
        payload = (folder / "parameters.npz").read_bytes()
        if (
            info["format"] != "mobility-diagnostics-1"
            or info["scope"] != "synthetic"
            or info["classes"] != list(PRIMARY)
            or info["parameters"] != digest(payload)
            or sorted(info["data"]) != ["dev", "fit"]
        ):
            raise ValueError("diagnostic manifest")
        with np.load(io.BytesIO(payload), allow_pickle=False) as data:
            arrays = {k: data[k] for k in data.files}
        kernel = arrays.pop("filter")
        checks = Checks(**{k.name: arrays.pop(k.name) for k in fields(Checks)})
        net = Detector(info["recipe"]["kind"], info["recipe"]["width"], arrays)
        return cls(kernel, checks, net, digest(raw))
