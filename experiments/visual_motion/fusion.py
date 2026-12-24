"""Portable causal camera fusion, masked geometry, and an integrated least-squares control."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import io
import numpy as np

from wheel_localization import signals as S, model as W
from rover_replay.records import parse, canonical, digest
from . import evidence as E

NETWORKS = ("point", "temporal", "corrected")
TRAINED = ("constant", *NETWORKS)
BASELINES = ("nominal", *E.EXPERTS, "guard", "robust")
METHODS = (*BASELINES, *TRAINED)
PRIMARY = "corrected"
HIDDEN = 48
OUTPUTS = 2 * E.COUNT + 3
MAX_CORRECTION = 0.045
START = (-0.5, -3.5, -3.0, 0.0, 1.0)


@dataclass(frozen=True)
class Prediction:
    velocity: np.ndarray
    weights: np.ndarray | None = None
    scale: np.ndarray | None = None

    def track(self, b):
        return S.integrate(self.velocity, b.omega)


def hard(b, expert):
    use = b.valid[..., expert, None]
    return Prediction(np.where(use, b.choices[..., expert, :], b.local))


def guard(b, view):
    """Use a constrained camera translation only with independent support."""
    m = view.images
    stereo, gyro, direct = m[..., 1, :], m[..., 2, :], m[..., 3, :]

    def near(a, c, tolerance):
        return np.linalg.norm(a[..., 1:3] - c[..., 1:3], axis=-1) <= tolerance

    stable = (stereo[..., 0] > 0) & (stereo[..., 10] < 0.016) & (stereo[..., 9] < 1.75)
    trusted = (
        (gyro[..., 0] > 0)
        & (gyro[..., 6] >= 18)
        & (gyro[..., 8] <= 0.48)
        & (gyro[..., 13] <= 0.4)
    )
    agreed = trusted & stable & near(stereo, gyro, 0.12)
    refined = (
        agreed
        & (direct[..., 0] > 0)
        & (direct[..., 12] < 7.0)
        & near(direct, gyro, 0.10)
    )
    velocity = np.where(agreed[..., None], gyro[..., 1:3], b.local)
    return Prediction(np.where(refined[..., None], direct[..., 1:3], velocity))


def robust(b, view):
    """Bound the innovation against the local scale when repeated texture aliases."""
    g = guard(b, view).velocity
    y = view.images[..., 2, :]
    clean = (
        (y[..., 0] > 0)
        & (y[..., 5] > 0.96 * y[..., 4])
        & (y[..., 9] < 1.1)
        & (y[..., 8] < 0.36)
    )
    gap = np.linalg.norm(g - b.local, axis=-1)
    gain = 2.0 if b.mode == "none" else 0.5
    blend = np.minimum(1.0, gain * (b.spread + 0.015) / np.maximum(gap, 1.0e-9))
    blend *= np.where(clean, 1.0, 0.2)
    return Prediction(b.local + blend[..., None] * (g - b.local))


def constant_fit(b, truth):
    """One fitted optical fraction per layout, shared by both horizontal axes."""
    local = S.integrate(b.local, b.omega)[..., :2]
    direct = hard(b, E.EXPERTS.index("direct")).track(b)[..., :2]
    delta = direct - local

    def shared(x):
        return float(x.mean() + x[:, -1].mean())

    den = shared(delta**2)
    frac = shared(delta * (truth[..., :2] - local)) / max(den, 1.0e-12)
    return np.array([np.clip(frac, 0.0, 1.0)], np.float32)


def geometry(name, b, view):
    if name == "nominal":
        return Prediction(S.baseline(view.rates))
    if name == "robust":
        return robust(b, view)
    if name == "guard":
        return guard(b, view)
    if name in E.EXPERTS:
        return hard(b, E.EXPERTS.index(name))
    raise ValueError("geometry method")


def layers(name):
    if name not in NETWORKS:
        raise ValueError("gate architecture")
    return () if name == "point" else E.LAYERS


def schema(name):
    if name == "constant":
        return {m: (1,) for m in E.MODES}
    h = HIDDEN
    dims = {
        "embed.weight": (h, E.WIDTH),
        "embed.bias": (h,),
        "read.weight": (OUTPUTS, h),
        "read.bias": (OUTPUTS,),
    }
    for i in range(len(layers(name))):
        dims[f"base.{i}.weight"] = (h, h)
        dims[f"base.{i}.bias"] = (h,)
        dims[f"memory.{i}.weight"] = (h, h)
    return dims


def decode(name, b, out):
    if (
        name not in NETWORKS
        or out.shape != (*b.omega.shape, OUTPUTS)
        or not np.isfinite(out).all()
    ):
        raise ValueError("invalid gate output")
    scores = out[..., : 2 * E.COUNT].reshape(*b.omega.shape, E.COUNT, 2)
    allowed = b.valid[..., None]
    masked = np.where(allowed, scores, -np.inf)
    mass = np.exp(masked - masked.max(axis=-2, keepdims=True))
    weights = mass / mass.sum(axis=-2, keepdims=True)
    velocity = (b.choices * weights).sum(axis=-2)
    present = b.valid[..., 1:].any(axis=-1)
    if name == "corrected":
        velocity += MAX_CORRECTION * np.tanh(out[..., -3:-1]) * present[..., None]
    scale = np.exp((out[..., -1] - 4).clip(-7, 0.5))
    return Prediction(
        np.where(present[..., None], velocity, b.local),
        weights,
        np.where(present, scale, b.spread),
    )


@dataclass(frozen=True)
class Model:
    name: str
    weights: dict
    key: str = ""

    def __post_init__(self):
        dims = schema(self.name)
        if set(dims) != set(self.weights):
            raise ValueError("gate parameter names")
        for k, shape in dims.items():
            x = self.weights[k]
            S.finite(x, shape, 500)
            if x.dtype != np.float32 or (
                self.name == "constant" and not 0 <= x[0] <= 1
            ):
                raise ValueError("gate parameter")

    @classmethod
    def load(cls, root, name, local_key, *, pilot=False, sources=None):
        if name not in TRAINED:
            raise ValueError("gate name")
        path = Path(root) / name
        record = (path / "fit.json").read_bytes()
        raw = (path / "weights.npz").read_bytes()
        log = (path / "epochs.json").read_bytes()
        m = parse(record)
        if (
            m["format"] != "stereo-gate-1"
            or m["kind"] != name
            or m["local"] != local_key
            or not local_key
            or m["pilot"] is not pilot
            or m["sha"] != digest(raw)
            or m["curve"] != digest(log)
            or not m["sources"]
            or (sources is not None and sources != m["sources"])
            or record != canonical(m) + b"\n"
        ):
            raise ValueError("wrong camera gate")
        with np.load(io.BytesIO(raw), allow_pickle=False) as f:
            if len(f.files) != len(set(f.files)):
                raise ValueError("duplicate gate parameter")
            return cls(name, dict(f), digest(record))

    def __call__(self, b: E.Batch):
        w = self.weights
        if self.name == "constant":
            direct = hard(b, E.EXPERTS.index("direct")).velocity
            return Prediction(b.local + w[b.mode] * (direct - b.local))

        def affine(x, key):
            y = x @ w[key + ".weight"].T
            if key + ".bias" in w:
                y += w[key + ".bias"]
            return y

        h = W.unit(affine(b.features, "embed"))
        for i, delay in enumerate(layers(self.name)):
            z = affine(h, f"base.{i}")
            if delay < h.shape[1]:
                z[:, delay:] += affine(h[:, :-delay], f"memory.{i}")
            h = h + 0.65 * W.unit(z)
        return decode(self.name, b, affine(h, "read"))
