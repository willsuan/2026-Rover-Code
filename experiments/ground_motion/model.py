"""Masked per-axis translation estimates with gated causal temporal corrections."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import io

import numpy as np
from rover_replay.records import digest, parse, canonical
from wheel_localization import model as W
from visual_motion import fusion as F
from . import inputs as I

HIDDEN = 40
DELAYS = (1, 2, 4, 8)
MEMORY = sum(DELAYS) + 1
LIMIT = 0.045


def sources(mode):
    if mode not in I.MODES:
        raise ValueError("unknown observer")
    return 2 if mode == "mono" else 3


def shapes(mode):
    h = HIDDEN
    n = 2 * sources(mode) + 3
    dims = {
        "embed.weight": (h, I.WIDTH[mode]),
        "embed.bias": (h,),
        "read.weight": (n, h),
        "read.bias": (n,),
    }
    for j in range(len(DELAYS)):
        dims[f"local.{j}.weight"] = (2 * h, h)
        dims[f"local.{j}.bias"] = (2 * h,)
        dims[f"past.{j}.weight"] = (2 * h, h)
    return dims


def residual(z):
    a, b = np.split(z, 2, axis=-1)
    return 0.6 * np.tanh(a) / (1 + np.exp(-b.clip(-30, 30)))


def decode(b, y):
    if (
        y.shape != (*b.mask.shape[:2], 2 * b.mask.shape[-1] + 3)
        or not np.isfinite(y).all()
    ):
        raise ValueError("unexpected mixture")
    available = b.mask[..., 1:].any(-1)
    masked = np.where(b.mask[..., None], y[..., :-3].reshape(*b.mask.shape, 2), -np.inf)
    ex = np.exp(masked - masked.max(-2, keepdims=True))
    weights = ex / ex.sum(-2, keepdims=True)
    v = (b.choices * weights).sum(-2) + LIMIT * np.tanh(y[..., -3:-1])
    scale = np.exp((y[..., -1] - 4).clip(-7.0, 0.5))
    return F.Prediction(
        np.where(available[..., None], v, b.choices[..., 0, :]),
        weights,
        np.where(available, scale, b.scale),
    )


@dataclass(frozen=True)
class Model:
    mode: str
    weights: dict
    key: str = ""

    def __post_init__(self):
        schema = shapes(self.mode)
        if set(self.weights) != set(schema):
            raise ValueError("invalid gate layers")
        for k, shape in schema.items():
            a = self.weights[k]
            if (
                a.shape != shape
                or a.dtype != np.float32
                or not np.isfinite(a).all()
                or np.max(abs(a)) > 100
            ):
                raise ValueError("invalid gate parameters")
            a.flags.writeable = False

    def __call__(self, b):
        if b.mode != self.mode:
            raise ValueError("different sensor layout")
        w = self.weights
        h = W.unit(b.features @ w["embed.weight"].T + w["embed.bias"])
        for i, lag in enumerate(DELAYS):
            z = h @ w[f"local.{i}.weight"].T + w[f"local.{i}.bias"]
            if h.shape[1] > lag:
                z[:, lag:] += h[:, :-lag] @ w[f"past.{i}.weight"].T
            h = h + residual(z)
        return decode(b, h @ w["read.weight"].T + w["read.bias"])

    @classmethod
    def load(cls, root, mode, *, pilot=False, inputs=None):
        sources(mode)
        folder = Path(root) / mode
        raw = (folder / "model.json").read_bytes()
        meta = parse(raw)
        buf = (folder / "model.npz").read_bytes()
        if (
            meta["format"] != "ground-estimate-1"
            or meta["scope"] != "synthetic"
            or meta["pilot"] is not pilot
            or meta["mode"] != mode
            or meta["code"]["model"] != digest(Path(__file__).read_bytes())
            or (inputs is not None and inputs != meta["inputs"])
            or meta["weights"] != digest(buf)
            or meta["local"] != I.L.PROFILE
            or meta["camera"] != (I.P.PROFILE if mode == "dual" else None)
            or meta["epochs"] != digest((folder / "epochs.json").read_bytes())
            or canonical(meta) + b"\n" != raw
        ):
            raise ValueError("incompatible ground model")
        with np.load(io.BytesIO(buf), allow_pickle=False) as z:
            if len(z.files) != len(set(z.files)):
                raise ValueError("repeated weights")
            return cls(mode, dict(z), digest(raw))
