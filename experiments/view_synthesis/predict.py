"""Numeric inference from current stereo and a specified optical-frame motion.

These are photometric parameters. No corrected depth or visibility decision
is exported to a navigation process.
"""

from __future__ import annotations
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from types import MappingProxyType

import numpy as np

from rover_replay.records import canonical, digest, natural, parse
from .dataset import INPUT
from .samples import STATIC

NETS = ("appearance", "static", "full")
KINDS = ("linear", *NETS)
DIM = len(INPUT)
S = len(STATIC)


@dataclass(frozen=True)
class Estimate:
    delta: np.ndarray  # epipolar offset relative to the measured disparity
    mean: np.ndarray  # predicted grayscale at the landing coordinate
    scale: np.ndarray  # Laplace scale in intensity units

    def check(self, n):
        if (
            any(
                a.shape != (n,) or not np.isfinite(a).all()
                for a in (self.delta, self.mean, self.scale)
            )
            or np.any(abs(self.delta) > 1)
            or np.any((self.mean < 0) | (self.mean > 255))
            or np.any((self.scale < 0.5) | (self.scale > 80))
        ):
            raise ValueError("photometric output")
        return self


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def conventional(x, delta, *, smooth=0.0):
    """Attenuate the centre-to-neighbour contrast, without the target frame."""
    if smooth not in (0.0, 0.25):
        raise ValueError("contrast blending")
    value = x[:, 3] - smooth * (x[:, 5] + x[:, 6]) * 0.25
    # Proxy dispersion for ranking. It is deliberately not learned.
    uncertainty = 3.0 + 0.18 * x[:, 4] + 0.35 * x[:, S + 3] + 1.5 * x[:, 2]
    return Estimate(
        np.broadcast_to(delta, (len(x),)),
        np.clip(value, 0, 255),
        np.clip(uncertainty, 0.5, 80),
    ).check(len(x))


def shapes(kind, width):
    shape = dict(center=(DIM,), spread=(DIM,))
    if kind == "linear":
        if natural(width) != 0:
            raise ValueError("unexpected linear width")
        return dict(**shape, correction=(DIM + 1,), dispersion=(DIM + 1,))
    if kind not in NETS:
        raise ValueError("photometric model kind")
    h = natural(width, 4, 128)
    for k, m, n in (
        ("surface", S, h),
        ("mix", h, h),
        ("depth", h, 1),
        ("view", h + DIM - S, h),
        ("head", h, 3),
    ):
        shape[k + ".weight"] = (n, m)
        shape[k + ".bias"] = (n,)
    return shape


def check_weights(kind, width, weights):
    expected = shapes(kind, width)
    if (
        set(weights) != set(expected)
        or any(
            a.dtype != np.float32
            or a.shape != expected[k]
            or not np.isfinite(a).all()
            or np.abs(a).max() > 1e5
            for k, a in weights.items()
        )
        or np.any(weights["spread"] < 1e-5)
    ):
        raise ValueError("photometric weights")


def predict(kind, w, x):
    if (
        not isinstance(x, np.ndarray)
        or x.ndim != 2
        or x.shape[1] != DIM
        or x.dtype != np.float32
        or not np.isfinite(x).all()
        or np.any((x[:, 3] < 0) | (x[:, 3] > 255))
    ):
        raise ValueError("photometric inputs")
    z = np.clip((x - w["center"]) / w["spread"], -6.0, 6.0)
    if kind == "linear":

        def affine(a):
            return z @ a[:-1] + a[-1]

        delta = np.zeros(len(x), dtype=np.float32)
        value = x[:, 3] + np.clip(affine(w["correction"]), -30, 30)
        scale = np.exp(np.clip(affine(w["dispersion"]), -0.5, 4.3))
    else:

        def dense(a, name):
            return a @ w[name + ".weight"].T + w[name + ".bias"]

        static = np.maximum(dense(z[:, :S], "surface"), 0)
        h = np.maximum(dense(static, "mix"), 0)
        # A single offset is shared by all candidate poses.
        delta = np.tanh(dense(h, "depth")[:, 0])
        if kind == "appearance":
            delta.fill(0)
        if kind == "static":
            z[:, S:] = 0.0
        h = np.maximum(dense(np.column_stack((h, z[:, S:])), "view"), 0)
        out = dense(h, "head")
        contrast = (x[:, 5] + x[:, 6]) * 0.25
        value = x[:, 3] - sigmoid(out[:, 0] - 1) * contrast + 10.0 * np.tanh(out[:, 1])
        scale = 0.5 + np.exp(np.clip(out[:, 2] + 1.8, -2.5, 4.3))
    return Estimate(delta, np.clip(value, 0, 255), scale).check(len(x))


@dataclass(frozen=True)
class Model:
    kind: str
    width: int
    identity: str
    inputs: dict
    weights: dict

    @classmethod
    def load(cls, directory, *, expected=None):
        path = Path(directory)
        meta = (path / "model.json").read_bytes()
        m = parse(meta)
        recipe = m["recipe"]
        raw = (path / "parameters.npz").read_bytes()
        if (
            m["version"] != 1
            or len(raw) > 512 * 1024
            or recipe["columns"] != list(INPUT)
            or digest(raw) != m["sha256"]
            or set(m["inputs"]) != {"fit", "dev"}
            or any(len(v) != 64 for v in m["inputs"].values())
            or (expected is not None and canonical(m["inputs"]) != canonical(expected))
            or digest((path / "epochs.json").read_bytes()) != m["history"]
        ):
            raise ValueError("photometric model identity")
        kind, width = recipe["kind"], recipe["width"]
        expected_keys = shapes(kind, width)
        with np.load(BytesIO(raw), allow_pickle=False) as data:
            if set(data.files) != set(expected_keys) or len(data.files) != len(
                expected_keys
            ):
                raise ValueError("photometric model fields")
            w = {k: data[k] for k in data}
        check_weights(kind, width, w)
        for v in w.values():
            v.flags.writeable = False
        return cls(kind, width, digest(meta), m["inputs"], MappingProxyType(w))

    def predict(self, x):
        return predict(self.kind, self.weights, x)

    def forecast(self, s, q):
        if len(s) != len(q) or not np.all(q.visible):
            raise ValueError("joint source and query support required")
        return self.predict(np.column_stack((s.features, q.motion)))
