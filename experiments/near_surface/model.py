"""Numerical inference with the previous detector's architecture and new inputs."""

from __future__ import annotations
from pathlib import Path
from dataclasses import dataclass
import io
import numpy as np
from low_obstacles import model as M
from rover_replay.records import canonical, digest, parse
from . import measure

VARIANTS = ("range", "color")


def features(raw, variant):
    if (
        variant not in VARIANTS
        or raw.dtype != np.float16
        or raw.shape[1:] != measure.LAYOUT
        or not np.isfinite(raw).all()
    ):
        raise ValueError("invalid surface features")
    x = raw.astype(np.float32)
    if variant == "range":
        x[:, :, 6:] = 0.0
    return x


def identity():
    return {
        k: digest(Path(v).read_bytes())
        for k, v in (
            ("model", __file__),
            ("conv", M.__file__),
            ("geometry", M.G.__file__),
            ("measure", measure.__file__),
        )
    }


@dataclass(frozen=True)
class Reader:
    variant: str
    network: M.Model
    key: str

    def __post_init__(self):
        if self.variant not in VARIANTS or self.network.mode != "distance":
            raise ValueError("unexpected surface detector")

    def __call__(self, raw):
        return self.network(features(raw, self.variant))

    @classmethod
    def load(cls, folder, variant, *, pilot=False, keys=None):
        if variant not in VARIANTS:
            raise ValueError("unknown input channels")
        root = folder / variant
        source = (root / "model.json").read_bytes()
        weights = (root / "weights.npz").read_bytes()
        logs = (root / "epochs.json").read_bytes()
        doc = parse(source)
        if (
            canonical(doc) + b"\n" != source
            or doc["format"] != "burst-reader-1"
            or doc["scope"] != "synthetic"
            or doc["pilot"] is not pilot
            or doc["variant"] != variant
            or doc["reader"] != identity()
            or doc["weights"] != digest(weights)
            or doc["log"] != digest(logs)
            or doc["best"] != min(parse(logs), key=lambda x: x["loss"])
            or (keys is not None and doc["inputs"] != keys)
        ):
            raise ValueError("different temporal network")
        with np.load(io.BytesIO(weights), allow_pickle=False) as w:
            if len(set(w.files)) != len(w.files):
                raise ValueError("duplicate weight")
            return cls(variant, M.Model(dict(w), "distance"), digest(source))
