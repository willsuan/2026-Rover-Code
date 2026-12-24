"""Frozen, bounded image confidence models with no training or simulator dependency."""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
import numpy as np

from rover_replay.records import digest, parse
from .. import profile
from . import features as F


def expected():
    shapes = {"constant": (1,)}
    for method, count in F.COUNTS.items():
        for name, dims in dict(
            center=(count,),
            scale=(count,),
            w1=(32, count),
            b1=(32,),
            w2=(16, 32),
            b2=(16,),
            w3=(1, 16),
            b3=(1,),
        ).items():
            shapes[method + "_" + name] = dims
    return shapes


@dataclass(frozen=True)
class Model:
    weights: dict
    method: str
    key: str = ""

    def __post_init__(self):
        dims = expected()
        if self.method not in F.METHODS or set(self.weights) != set(dims):
            raise ValueError("recovery model schema")
        for name, shape in dims.items():
            a = self.weights[name]
            if (
                a.shape != shape
                or a.dtype != np.float64
                or not np.isfinite(a).all()
                or np.max(abs(a)) > 1000.0
                or (name.endswith("_scale") and a.min() < 1e-6)
            ):
                raise ValueError("invalid recovery parameters")
            a.flags.writeable = False
        if not 0.0 <= self.weights["constant"][0] <= 1.0:
            raise ValueError("unbounded fitted weight")

    def fraction(self, method, x):
        if (
            method not in F.FITTED
            or x.ndim != 2
            or x.shape[1] != F.COUNTS["context"]
            or not np.isfinite(x).all()
        ):
            raise ValueError("invalid registration batch")
        if method == "constant":
            return np.full(len(x), self.weights["constant"][0])

        def get(name):
            return self.weights[method + "_" + name]

        h = np.clip(
            (x[:, : F.COUNTS[method]] - get("center")) / get("scale"), -6.0, 6.0
        )
        for i in range(1, 4):
            # Fixed reduction order so one packet and a batch have identical outputs.
            h = np.einsum("ni,oi->no", h, get("w" + str(i)), optimize=False) + get(
                "b" + str(i)
            )
            if i < 3:
                h = np.tanh(h)
        return 1 / (1 + np.exp(-h[:, 0].clip(-40.0, 40.0)))

    @classmethod
    def load(cls, folder, *, pilot=False, expected_key=None):
        info = (folder / "selection.json").read_bytes()
        key = digest(info)
        doc = parse(info)
        raw = (folder / "weights.npz").read_bytes()
        if (
            doc["format"] != "reacquire-1"
            or doc["pilot"] is not pilot
            or doc["scope"] != "synthetic"
            or doc["camera"] != profile.PROFILE
            or doc["weights"] != digest(raw)
            or doc["curve"] != digest((folder / "epochs.json").read_bytes())
            or doc["model"] != digest(Path(__file__).read_bytes())
            or doc["features"] != digest(Path(F.__file__).read_bytes())
            or (expected_key is not None and expected_key != key)
        ):
            raise ValueError("different recovery bundle")
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            if len(archive.files) != len(set(archive.files)):
                raise ValueError("duplicate recovery weights")
            return cls(dict(archive), doc["selected"], key)
