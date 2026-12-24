"""Compact, reflection-equivariant causal corrections. No training runtime needed."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import io
import numpy as np

from rover_replay.records import parse, canonical, digest
from . import signals as S, features as F

KINDS = ("ridge", "point", "temporal", "mixed")


def schema(kind):
    h = F.HIDDEN
    if kind == "ridge":
        return {m: (F.WIDTH, 2) for m in S.MODES}
    if kind not in KINDS:
        raise ValueError("model name")
    shapes = {
        "embed.weight": (h, F.WIDTH),
        "embed.bias": (h,),
        "read.weight": (3, h),
        "read.bias": (3,),
    }
    if kind != "point":
        for i in range(len(F.DILATIONS)):
            shapes[f"local.{i}.weight"] = (h, h)
            shapes[f"local.{i}.bias"] = (h,)
            shapes[f"past.{i}.weight"] = (h, h)
    return shapes


def numeric(weights):
    b = io.BytesIO()
    np.savez(b, **weights)
    return b.getvalue()


def unit(x):
    return x / (1 + np.exp(-x.clip(-35.0, 35.0)))


def flow(weights, a, temporal):
    def linear(name, x):
        y = x @ weights[name + ".weight"].T
        if name + ".bias" in weights:
            y += weights[name + ".bias"]
        return y

    h = unit(linear("embed", a))
    if temporal:
        for i, lag in enumerate(F.DILATIONS):
            z = linear(f"local.{i}", h)
            if lag < h.shape[1]:
                z[:, lag:] += linear(f"past.{i}", h[:, :-lag])
            h = h + 0.65 * unit(z)
    return linear("read", h)


@dataclass(frozen=True)
class Estimate:
    velocity: np.ndarray
    spread: np.ndarray | None

    def track(self, x):
        return S.integrate(self.velocity, x.omega)


@dataclass(frozen=True)
class Model:
    name: str
    weights: dict
    key: str = ""

    def __post_init__(self):
        required = schema(self.name)
        if set(self.weights) != set(required):
            raise ValueError("parameter names")
        for k, shape in required.items():
            a = self.weights[k]
            if (
                a.dtype != np.dtype("float32")
                or a.shape != shape
                or not np.isfinite(a).all()
                or abs(a).max() > 500
            ):
                raise ValueError("invalid odometry parameter")

    @classmethod
    def load(cls, root, name):
        path = Path(root) / name
        manifest = (path / "fit.json").read_bytes()
        recipe = parse(manifest)
        raw = (path / "weights.npz").read_bytes()
        if (
            recipe["format"] != "wheel-observer-1"
            or recipe["kind"] != name
            or recipe["sha"] != digest(raw)
            or not recipe.get("sources")
            or canonical(recipe) + b"\n" != manifest
        ):
            raise ValueError("wrong odometry model")
        with np.load(io.BytesIO(raw), allow_pickle=False) as f:
            return cls(name, {k: f[k] for k in f.files}, digest(manifest))

    def __call__(self, x: S.Evidence):
        b = F.prepare(x)
        if self.name == "ridge":
            w = self.weights[x.mode]
            pair = (
                b.original @ w + (b.reflected @ w) * np.array([1, -1], np.float32)
            ) * 0.5
            return Estimate(F.combine(b, pair), None)
        y = flow(
            self.weights,
            np.concatenate((b.original, b.reflected)),
            self.name != "point",
        )
        a, z = np.split(y, 2, axis=0)
        residual = 0.10 * (a[..., :2] + z[..., :2] * np.array([1, -1], np.float32))
        spread = np.exp((0.5 * (a[..., 2] + z[..., 2]) - 4.0).clip(-7.0, 0.5))
        return Estimate(F.combine(b, residual), spread)


def ridge(training):
    """Separate fits give each hardware layout its own coefficients."""
    out = {}
    for m in S.MODES:
        size = F.WIDTH
        gram = np.zeros((size, size))
        rhs = np.zeros((size, 2))
        for i in range(0, len(training), 512):
            s = training.take(slice(i, i + 512))
            x = S.Evidence.select(s.raw, m)
            b = F.prepare(x)
            y = S.velocity(s.truth)
            y[..., 0] -= b.anchor
            for col, sign in ((b.original, 1.0), (b.reflected, -1.0)):
                design = col.reshape(-1, size).astype(float)
                gram += design.T @ design
                rhs += design.T @ (y.reshape(-1, 2) * [1.0, sign])
        gram += np.eye(size) * 2 * len(training) * training.raw.shape[1] * 1.0e-6
        out[m] = np.linalg.solve(gram, rhs).astype(np.float32)
    return out
