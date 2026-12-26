"""Load only registered arrays from a digest-pinned segmentation and pair head."""

from __future__ import annotations
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import numpy as np
from rover_replay.records import canonical, digest, parse

from . import compare

NAMES = ("dense", "paired")
METHODS = ("saliency", "dense", "paired", "dense_score", "paired_score")
SHAPES = {
    "0.weight": (16, 4, 4, 4),
    "0.bias": (16,),
    "2.weight": (24, 16, 3, 3),
    "2.bias": (24,),
    "4.weight": (24, 24, 3, 3),
    "4.bias": (24,),
    "6.weight": (16, 24, 3, 3),
    "6.bias": (16,),
    "8.weight": (1, 16, 1, 1),
    "8.bias": (1,),
    "center": (21,),
    "scale": (21,),
    "read.0.weight": (16, 21),
    "read.0.bias": (16,),
    "read.2.weight": (1, 16),
    "read.2.bias": (1,),
}


def files():
    base = Path(__file__).parent
    names = (
        "model.py",
        "surface.py",
        "compare.py",
        "archive.py",
        "train.py",
        "../capture.py",
        "../corpus.py",
        "../render.py",
        "../../terrain_forecast/sensor.py",
    )
    return {k: digest((base / k).read_bytes()) for k in names}


def decode(blob, expected):
    if len(blob) > 100000 or digest(blob) != expected:
        raise ValueError("incorrect stereo reader file")
    with np.load(BytesIO(blob), allow_pickle=False) as data:
        if sorted(data.files) != sorted(SHAPES):
            raise ValueError("incomplete stereo model")
        result = {}
        for name, shape in SHAPES.items():
            value = data[name]
            if (
                value.dtype != np.dtype("<f4")
                or value.shape != shape
                or not np.isfinite(value).all()
                or np.max(abs(value)) > 1e4
                or name == "scale"
                and np.min(value) < 0.009
            ):
                raise ValueError("invalid numerical parameter " + name)
            value.flags.writeable = False
            result[name] = value
    return result


def head(weights, vec):
    if vec.ndim != 2 or vec.shape[1] != 21 or not np.isfinite(vec).all():
        raise ValueError("invalid pair features")

    def linear(x, name):
        return (
            np.einsum("ij,kj->ik", x, weights[name + ".weight"].astype(float))
            + weights[name + ".bias"]
        )

    x = (vec - weights["center"]) / weights["scale"]
    h = linear(x, "read.0")
    return linear(h / (1 + np.exp(-np.clip(h, -60, 60))), "read.2")[:, 0]


def load(folder, signature, *, pilot=False):
    blob = (folder / "fit.json").read_bytes()
    doc = parse(blob)
    if (
        digest(blob) != signature
        or canonical(doc) != blob
        or doc["version"] != "stereo-agreement-1"
        or doc["pilot"] is not pilot
        or doc["files"] != files()
        or set(doc["runs"]) != set(NAMES)
    ):
        raise ValueError("unregistered model selection")
    models = {
        k: decode((folder / (k + ".npz")).read_bytes(), doc["runs"][k]["weights"])
        for k in NAMES
    }
    return models, doc


@dataclass(frozen=True)
class Projection:
    predictions: dict
    rgb_ok: np.ndarray
    terrain: object

    def evaluate(self, rgb, depth, weights):
        if set(self.predictions) != set(METHODS[:3]):
            raise ValueError("incomplete projection")
        v = self.terrain.raised[depth]
        w = self.terrain.support[depth]
        out = {}
        for k, maps in self.predictions.items():
            p = maps[rgb]
            out[k] = compare.disagreement(p, v, w).astype(float)
            if k in NAMES:
                out[k + "_score"] = head(weights[k], compare.evidence(p, v, w))
        return out, self.rgb_ok[rgb] & self.terrain.usable[depth]


def infer(inputs, weights):
    """Single-source numerical implementation of the tiny RGB encoder."""
    if (
        inputs.shape[1:] != (4, 32, 96)
        or inputs.dtype != np.float32
        or not 1 <= len(inputs) <= 64
        or not np.isfinite(inputs).all()
    ):
        raise ValueError("normalized camera crop")
    x = inputs
    for i, stride, pad, dilation in (
        (0, 2, 1, 1),
        (2, 1, 1, 1),
        (4, 1, 2, 2),
        (6, 1, 1, 1),
        (8, 1, 0, 1),
    ):
        name = str(i)
        kernel = weights[name + ".weight"]
        length = (kernel.shape[-1] - 1) * dilation + 1
        y = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad))) if pad else x
        windows = np.lib.stride_tricks.sliding_window_view(
            y, (length, length), axis=(2, 3)
        )
        cells = windows[:, :, ::stride, ::stride, ::dilation, ::dilation].transpose(
            0, 2, 3, 1, 4, 5
        )
        rows = np.ascontiguousarray(cells).reshape(-1, np.prod(kernel.shape[1:]))
        z = rows @ kernel.reshape(len(kernel), -1).T + weights[name + ".bias"]
        x = z.reshape(*cells.shape[:3], -1).transpose(0, 3, 1, 2)
        gate = 1 / (1 + np.exp(-np.clip(x, -60, 60)))
        if i == 8:
            return gate[:, 0].copy()
        x = x * gate
    raise ArithmeticError("missing decoder")
