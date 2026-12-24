"""Evaluate numeric stationary height models without a learning runtime."""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
import numpy as np

from rover_replay.records import canonical, digest, parse
from . import features as f

VERSION = "surface-context-1"
LIMIT = 0.082
ARCH = {
    "local": (8, (1, 1)),
    "context": (16, (1, 1, 2, 4, 2, 1)),
}
GRID = tuple(range(10, 91, 5))


def layout(kind):
    if kind not in ARCH:
        raise ValueError("unknown height estimator")
    width, rates = ARCH[kind]
    inputs = len(f.CHANNELS)
    shapes = {}
    for j, k in enumerate(rates):
        shapes[f"blocks.{j}.weight"] = (width, inputs, 3, 3)
        shapes[f"blocks.{j}.bias"] = (width,)
        inputs = width
    shapes["head.weight"] = (2, width, 1, 1)
    shapes["head.bias"] = (2,)
    return shapes


def validate(kind, params):
    dims = layout(kind)
    if set(dims) != set(params):
        raise ValueError("height model parameters")
    for name, shape in dims.items():
        p = params[name]
        if (
            p.shape != shape
            or p.dtype != np.float32
            or not np.isfinite(p).all()
            or np.max(abs(p)) > 100
        ):
            raise ValueError("height model parameter " + name)


def conv(inputs, w, b, dilation):
    n, h, width, channels = inputs.shape
    d = dilation
    padded = np.pad(inputs, ((0, 0), (d, d), (d, d), (0, 0)))
    tiles = np.lib.stride_tricks.sliding_window_view(
        padded, (2 * d + 1, 2 * d + 1), axis=(1, 2)
    )
    flat = np.ascontiguousarray(tiles[..., ::d, ::d]).reshape(-1, channels * 9)
    return (flat @ w.reshape(len(w), -1).T + b).reshape(n, h, width, len(w))


def raw(kind, params, layers):
    if (
        layers.ndim != 4
        or not 1 <= len(layers) <= 128
        or layers.shape[1:] != f.SHAPE
        or layers.dtype not in (np.float16, np.float32)
        or not np.isfinite(layers).all()
        or np.max(abs(layers)) > 5
    ):
        raise ValueError("stereo channels")
    _, rates = ARCH[kind]
    # Preserve identical input precision for cached and live observations.
    x = np.ascontiguousarray(
        layers.astype("f2", copy=False).transpose(0, 2, 3, 1), dtype="f4"
    )
    for j, d in enumerate(rates):
        if j % 2 == 1:
            skip = x
        out = conv(x, params[f"blocks.{j}.weight"], params[f"blocks.{j}.bias"], d)
        if j > 0 and j % 2 == 0:
            out += skip
        x = np.maximum(out, 0.0)
    outputs = x @ params["head.weight"][:, :, 0, 0].T + params["head.bias"]
    if not np.isfinite(outputs).all():
        raise ValueError("non-finite surface prediction")
    return outputs.transpose(0, 3, 1, 2)


@dataclass(frozen=True)
class Maps:
    risk: np.ndarray
    height: np.ndarray
    raised: np.ndarray


def decode(values, observed, cut):
    if (
        values.ndim != 4
        or values.shape[1:] != (2, *f.PLAN)
        or values.dtype != np.float32
        or not np.isfinite(values).all()
        or observed.shape != (len(values),)
        or observed.dtype != np.bool_
        or type(cut) is not int
        or cut not in GRID
    ):
        raise ValueError("invalid stereo prediction")
    support = observed[:, None, None]
    risk = support / (1 + np.exp(-np.clip(values[:, 0], -35.0, 35.0)))
    height = support * np.clip(values[:, 1] * f.HEIGHT_SCALE, 0.0, 0.20)
    return Maps(risk, height, risk >= cut / 100.0)


@dataclass(frozen=True)
class Model:
    params: dict
    kind: str
    threshold: int
    identity: str
    meta: dict

    @classmethod
    def load(cls, folder):
        path = Path(folder)
        note = (path / "model.json").read_bytes()
        doc = parse(note)
        blob = (path / "weights.npz").read_bytes()
        kind, cut = doc["kind"], doc["threshold"]
        if (
            canonical(doc) + b"\n" != note
            or doc["format"] != VERSION
            or doc["scope"] != "synthetic"
            or doc["weights"] != digest(blob)
            or doc["channels"] != list(f.CHANNELS)
            or doc["target_m"] != LIMIT
            or type(cut) is not int
            or cut not in GRID
            or doc["context"]["features"] != digest(Path(f.__file__).read_bytes())
            or doc["inference"] != digest(Path(__file__).read_bytes())
        ):
            raise ValueError("wrong stationary height model")
        with np.load(io.BytesIO(blob), allow_pickle=False) as z:
            if len(z.files) != len(set(z.files)):
                raise ValueError("duplicate height weight")
            params = dict(z)
        validate(kind, params)
        for value in params.values():
            value.flags.writeable = False
        return cls(params, kind, cut, digest(note), doc)

    def batch(self, layers, observed):
        return decode(raw(self.kind, self.params, layers), observed, self.threshold)

    def predict(self, patch):
        ready = patch.preview.plane is not None and not patch.preview.reason
        s = self.batch(patch.channels[None], np.array([ready]))
        return Maps(s.risk[0], s.height[0], s.raised[0])
