"""Small residual and occupancy heads. Array-only inference on supported rays."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from active_grasp import bundles, surfaces
from grasp_revisit import trial as T
from rover_replay.records import canonical, digest, parse
from . import data, observe as O

HIDDEN = (36, 20)
SEED = 194629
EPOCHS = 24
LIMIT_MM = 12.0
LEVEL_MM = 4.0


def recipe(pilot):
    return dict(
        format="table-ray-guard-v1",
        scope="synthetic",
        pilot=pilot,
        methods=list(O.MODELS),
        hidden=list(HIDDEN),
        seed=SEED,
        epochs=2 if pilot else EPOCHS,
        scale_mm=O.SCALE,
        limit_mm=LIMIT_MM,
        level_mm=LEVEL_MM,
        prior=bundles.KEY,
        files={
            k: digest(Path(f).read_bytes())
            for k, f in dict(
                observer=O.__file__,
                capture=T.scene.__file__,
                data=data.__file__,
                code=__file__,
                labels=surfaces.__file__,
                trainer=Path(__file__).with_name("train.py"),
            ).items()
        },
    )


@dataclass(frozen=True)
class Readout:
    key: str
    weights: tuple

    def __post_init__(self):
        n = len(O.columns(self.key))
        shape = ((36, n), (36,), (20, 36), (20,), (2, 20), (2,))
        for w, expected in zip(self.weights, shape, strict=True):
            if (
                w.shape != expected
                or w.dtype != np.float32
                or not np.isfinite(w).all()
                or np.abs(w).max() > 100.0
            ):
                raise ValueError("invalid ray predictor")

    def raw(self, x):
        if x.ndim != 2 or x.shape[1] != O.WIDTH or not np.isfinite(x).all():
            raise ValueError("measurement fields")
        w, b, u, c, v, d = self.weights
        h = np.maximum(x[:, O.columns(self.key)] @ w.T + b, 0)
        h = np.maximum(h @ u.T + c, 0)
        return h @ v.T + d

    def __call__(self, x):
        raw = self.raw(x)
        height = x[:, 1] * O.SCALE + LIMIT_MM * np.tanh(raw[:, 0])
        return height, raw[:, 1]


def load(path, pilot=False):
    raw = path.read_bytes()
    doc = parse(raw)
    if (
        raw != canonical(doc) + b"\n"
        or any(doc.get(k) != v for k, v in recipe(pilot).items())
        or doc["key"] != digest(canonical(doc["weights"]))
        or set(doc["weights"]) != set(O.MODELS)
    ):
        raise ValueError("different trained ray heads")
    models = {
        k: Readout(k, tuple(np.array(w, np.float32) for w in v))
        for k, v in doc["weights"].items()
    }
    return models, digest(raw)
