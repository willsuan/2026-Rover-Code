"""Compact camera-exchange-invariant convolutional occupancy reader."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import io
import numpy as np
from rover_replay.records import canonical, digest, parse
from . import geometry as G

HIDDEN = 12
EMBED = 8
MODES = ("local", "distance")
LAYERS = {
    "encode": (EMBED, G.CHANNELS, 1),
    "combine": (HIDDEN, 2 * EMBED + 1, 3),
    "spatial": (HIDDEN, HIDDEN, 3),
    "project": (1, HIDDEN, 1),
}


def arrays():
    return {
        k + "." + field: shape
        for k, (y, x, j) in LAYERS.items()
        for field, shape in (("weight", (y, x, j, j)), ("bias", (y,)))
    }


def verify(weights):
    shapes = arrays()
    if set(weights) != set(shapes):
        raise ValueError("unknown obstacle layers")
    for k, shape in shapes.items():
        v = weights[k]
        if (
            v.shape != shape
            or v.dtype != np.float32
            or not np.isfinite(v).all()
            or np.max(np.abs(v)) > 100
        ):
            raise ValueError("invalid network weights")
        v.flags.writeable = False


def prepare(raw):
    if (
        raw.ndim != 5
        or raw.shape[1:] != (2, G.CHANNELS, G.HEIGHT, G.WIDTH)
        or not len(raw)
        or raw.dtype != np.float32
        or not np.isfinite(raw).all()
        or (raw[:, :, 0] < 0.0).any()
        or (raw[:, :, 4:7] < 0.0).any()
        or (raw[:, :, 4:7] > 1.0).any()
        or np.max(abs(raw)) > 1000
    ):
        raise ValueError("invalid camera evidence")
    return raw.clip(-4.0, 4.0)


def conv(x, w, k):
    kernels = w[k + ".weight"]
    size = kernels.shape[-1]
    if size == 3:
        xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
        patch = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(1, 2))
        x = patch.reshape(*x.shape[:3], -1)
    return x @ kernels.reshape(len(kernels), -1).T + w[k + ".bias"]


def context(mode):
    if mode not in MODES:
        raise ValueError("unknown coordinate model")
    if mode == "local":
        return np.zeros_like(G.Y, dtype=np.float32)
    return np.clip((np.abs(G.Y) - 0.018) / 0.012, -1.0, 1.0).astype("f4")


def logits(x, w, mode):
    b, _, c, h, k = x.shape
    y = conv(x.transpose(0, 1, 3, 4, 2).reshape(2 * b, h, k, c), w, "encode")
    a, d = np.maximum(0.0, y).reshape(b, 2, h, k, -1).transpose(1, 0, 2, 3, 4)
    distance = np.broadcast_to(context(mode)[None, :, :, None], (b, h, k, 1))
    merged = np.concatenate((0.5 * (a + d), abs(a - d), distance), axis=-1)
    hidden = np.maximum(0.0, conv(merged, w, "combine"))
    skip = np.maximum(0.0, conv(hidden, w, "spatial"))
    return conv(hidden + skip, w, "project")[..., 0]


@dataclass(frozen=True)
class Model:
    weights: dict
    mode: str
    key: str = ""

    def __post_init__(self):
        context(self.mode)
        verify(self.weights)

    def __call__(self, raw):
        x = prepare(raw)
        return np.concatenate(
            [
                logits(x[i : i + 16], self.weights, self.mode)
                for i in range(0, len(x), 16)
            ]
        )

    @classmethod
    def load(cls, root, mode, *, pilot=False, keys=None):
        context(mode)
        root = root / mode
        raw = (root / "model.json").read_bytes()
        doc = parse(raw)
        params = (root / "weights.npz").read_bytes()
        results = (root / "epochs.json").read_bytes()
        if (
            doc["format"] != "low-obstacles-1"
            or doc["scope"] != "synthetic"
            or doc["mode"] != mode
            or doc["pilot"] is not pilot
            or canonical(doc) + b"\n" != raw
            or doc["code"]["network"] != digest(Path(__file__).read_bytes())
            or doc["code"]["projection"] != digest(Path(G.__file__).read_bytes())
            or (keys is not None and doc["inputs"] != keys)
            or doc["weights"] != digest(params)
            or doc["history"] != digest(results)
            or doc["best"] != min(parse(results), key=lambda r: r["loss"])
        ):
            raise ValueError("inconsistent occupancy model")
        with np.load(io.BytesIO(params), allow_pickle=False) as obj:
            if len(set(obj.files)) != len(obj.files):
                raise ValueError("repeated weights")
            return cls(dict(obj), mode, digest(raw))
