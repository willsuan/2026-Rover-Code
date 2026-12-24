"""Portable past-only inference for whole-trajectory progress scores."""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
import zipfile
import numpy as np

from rover_replay.records import canonical, digest, parse
from . import evidence, features

MODELS = ("linear", "point", "temporal")
WIDTH = 16
RATES = (1, 2, 4)


def shape(kind):
    if kind not in MODELS:
        raise ValueError("unknown progress predictor")
    n = features.WIDTH
    layout = {"mean": (n,), "scale": (n,)}
    if kind != "linear":
        layout.update({"input.weight": (WIDTH, n), "input.bias": (WIDTH,)})
        for i in range(len(RATES)):
            layout[f"blocks.{i}.weight"] = (
                WIDTH,
                WIDTH,
                3 if kind == "temporal" else 1,
            )
            layout[f"blocks.{i}.bias"] = (WIDTH,)
        n = WIDTH
    return dict(layout, **{"out.weight": (1, n), "out.bias": (1,)})


def code():
    return {
        p.name: digest(p.read_bytes())
        for p in (Path(features.__file__), Path(evidence.__file__), Path(__file__))
    }


def silu(v):
    return v * (0.5 + 0.5 * np.tanh(0.5 * v))


@dataclass(frozen=True)
class Predictor:
    kind: str
    state: dict

    def __post_init__(self):
        layout = shape(self.kind)
        if set(layout) != set(self.state):
            raise ValueError("progress parameter names")
        for name, a in self.state.items():
            if (
                a.shape != layout[name]
                or a.dtype != np.float32
                or not np.isfinite(a).all()
                or np.max(abs(a)) > 100
                or (name == "scale" and a.min() < 1.0e-5)
            ):
                raise ValueError("progress parameter " + name)
            a.flags.writeable = False

    def scores(self, x):
        if (
            x.ndim != 3
            or not 1 <= x.shape[1] <= 36
            or not len(x)
            or x.shape[-1] != features.WIDTH
            or not np.isfinite(x).all()
        ):
            raise ValueError("progress features")
        w = self.state

        def dense(k, h):
            return h @ w[k + ".weight"].T + w[k + ".bias"]

        h = ((x.astype("f4") - w["mean"]) / w["scale"]).clip(-8.0, 8.0)
        if self.kind != "linear":
            h = silu(dense("input", h))
            for i, rate in enumerate(RATES):
                key = f"blocks.{i}"
                weight = w[key + ".weight"]
                out = h @ weight[:, :, -1].T + w[key + ".bias"]
                if self.kind == "temporal":
                    for lag in (1, 2):
                        t = lag * rate
                        out[:, t:] += h[:, :-t] @ weight[:, :, 2 - lag].T
                h = h + silu(out)
        return dense("out", h)[..., 0].astype(float)

    def __call__(self, observation):
        return self.scores(features.describe(observation))


def unpack(blob, kind):
    names = sorted(k + ".npy" for k in shape(kind))
    if len(blob) > 100000:
        raise ValueError("progress parameter size")
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        if sorted(z.namelist()) != names or any(
            f.file_size > 20000 for f in z.infolist()
        ):
            raise ValueError("progress parameter archive")
    with np.load(io.BytesIO(blob), allow_pickle=False) as f:
        return Predictor(kind, dict(f))


def load(folder, kind):
    folder = Path(folder) / kind
    raw = (folder / "model.json").read_bytes()
    meta = parse(raw)
    path = folder / "weights.npz"
    if (
        meta["format"] != "progress-classifier-1"
        or meta["scope"] != "synthetic"
        or meta["kind"] != kind
        or canonical(meta) + b"\n" != raw
        or meta["code"] != code()
        or path.stat().st_size > 100000
    ):
        raise ValueError("progress model manifest")
    blob = path.read_bytes()
    if meta["weights"] != digest(blob):
        raise ValueError("progress predictor changed")
    return unpack(blob, kind), meta, digest(raw)
