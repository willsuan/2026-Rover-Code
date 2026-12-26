"""Numerical scoring with no training or simulator dependency at inference."""

from __future__ import annotations
from dataclasses import dataclass
from io import BytesIO
import numpy as np
from . import motion, features

CHANNELS = len(features.CHANNELS)
SHAPES = {
    "center": (CHANNELS,),
    "scale": (CHANNELS,),
    "pair.weight": (24, CHANNELS),
    "pair.bias": (24,),
    "embed.weight": (12, 24),
    "embed.bias": (12,),
    "fuse.weight": (16, 36),
    "fuse.bias": (16,),
    "judge.weight": (1, 16),
    "judge.bias": (1,),
}


def decode(blob):
    if not isinstance(blob, bytes) or len(blob) > 100000:
        raise ValueError("unexpected compatibility weights")
    with np.load(BytesIO(blob), allow_pickle=False) as arrays:
        if sorted(arrays.files) != sorted(SHAPES):
            raise ValueError("wrong learned parameters")
        values = {}
        for name, shape in SHAPES.items():
            a = arrays[name]
            if (
                a.dtype != np.float32
                or a.shape != shape
                or not np.isfinite(a).all()
                or abs(a).max() > 1000
                or name == "scale"
                and (a < 1e-5).any()
            ):
                raise ValueError("invalid compatibility parameter")
            values[name] = a.astype(float)
    return values


def neural(x, model):
    """A single observation is sufficient. No batch statistics at test time."""

    def dense(z, name):
        # Fixed reduction order over each feature vector.
        return (
            np.einsum("...i,ki->...k", z, model[name + ".weight"])
            + model[name + ".bias"]
        )

    def swish(t):
        return t / (1 + np.exp(np.clip(-t, -60, 60)))

    normalized = np.clip((x - model["center"]) / model["scale"], -8, 8)
    z = swish(dense(normalized, "pair"))
    h = swish(dense(z, "embed"))
    pooled = np.concatenate((h.mean(-2), h.max(-2), h.min(-2)), axis=-1)
    return dense(swish(dense(pooled, "fuse")), "judge")[..., 0]


def scores(x, model):
    return dict(**features.simple(x), contrastive=neural(x, model))


def threshold(clean):
    """Fixed 1% alarm rule with strict comparison against a clean order statistic."""
    if clean.ndim != 1 or len(clean) < 99 or not np.isfinite(clean).all():
        raise ValueError("need 99 or more finite reference scores")
    rank = (99 * (len(clean) + 1) + 99) // 100
    return dict(
        n=len(clean), rank=rank, value=float(np.partition(clean, rank - 1)[rank - 1])
    )


def alarm(disagreement, supported, level):
    if (
        disagreement.ndim != 1
        or supported.shape != disagreement.shape
        or supported.dtype != np.bool_
        or not np.isfinite(disagreement).all()
        or type(level["n"]) is not int
        or level["n"] < 99
        or type(level["rank"]) is not int
        or level["rank"] != (99 * (level["n"] + 1) + 99) // 100
        or type(level["value"]) is not float
        or not np.isfinite(level["value"])
    ):
        raise ValueError("invalid alignment cutoff")
    return (~supported) | (disagreement > level["value"])


@dataclass(frozen=True)
class Check:
    status: str
    disagreement: float | None
    threshold: float

    @property
    def veto(self):
        return self.status in ("conflict", "unsupported")

    @property
    def strict(self):
        return self.status != "consistent-motion"


def inspect(video, gyro, *, encoder=None, record, model=None):
    """The caller must verify the independent exposure and sensor time records."""
    wheels = encoder is not None
    if record["wheels"] is not wheels or record["method"] not in features.NAMES:
        raise ValueError("wrong rate contract")
    method = record["method"]
    measured = motion.increments(gyro, encoder)
    vision, ok = motion.surface(video)
    level = record["level"]
    if not ok:
        return Check("unsupported", None, level["value"])
    x = features.compare(vision[None], measured[None], wheels=wheels)
    if method == "contrastive":
        if model is None:
            raise ValueError("trained model required")
        score = neural(x, model)
    else:
        score = features.simple(x)[method]
    if alarm(score, np.array([ok]), level)[0]:
        status = "conflict"
    elif not motion.informative(measured, wheels):
        status = "unresolved"
    else:
        status = "consistent-motion"
    return Check(status, float(score[0]), level["value"])
