"""Small portable keyframe filter. Only numeric weights are accepted."""

from __future__ import annotations

from base64 import b64decode, b64encode
from dataclasses import asdict, dataclass
from types import MappingProxyType

import numpy as np

from rover_replay.records import canonical, digest, parse
from visual_motion import profile
from . import design as D

HIDDEN = 48


def schema(recipe):
    if recipe.kind not in D.LEARNED:
        return {}
    h, d = HIDDEN, D.WIDTH
    outputs = 5 if recipe.residual else 3
    specs = {
        "center": (d,),
        "scale": (d,),
        "first.weight": (h, d),
        "first.bias": (h,),
        "final.weight": (outputs, h),
        "final.bias": (outputs,),
    }
    if recipe.memory:
        for name in ("ih", "hh"):
            specs["cell.weight_" + name + "_l0"] = (3 * h, h)
            specs["cell.bias_" + name + "_l0"] = (3 * h,)
    return specs


def affine(x, w, name, tag=""):
    return (
        np.einsum("...j,kj->...k", x, w[name + ".weight" + tag], optimize=False)
        + w[name + ".bias" + tag]
    )


def sigmoid(x):
    return 1 / (1 + np.exp(np.clip(-x, -60.0, 60.0)))


def recurrent(layer, state, weights):
    first = affine(layer, weights, "cell", "_ih_l0")
    second = affine(state, weights, "cell", "_hh_l0")
    r, z, v = np.split(first, 3, axis=-1)
    a, b, c = np.split(second, 3, axis=-1)
    update = sigmoid(z + b)
    proposal = np.tanh(v + sigmoid(r + a) * c)
    return proposal + update * (state - proposal)


def decode_scores(values, valid, yaw):
    logits = values[..., :3].copy()
    logits[..., 1:][~valid] = -np.inf
    w = np.exp(logits - logits.max(axis=-1, keepdims=True))
    w /= w.sum(axis=-1, keepdims=True)
    shift = np.zeros((*yaw.shape, 2))
    if values.shape[-1] == 5:
        raw = (D.LIMIT / np.sqrt(2.0)) * np.tanh(values[..., 3:])
        shift = D.rotate(raw, yaw) * w[..., 1:].sum(-1, keepdims=True)
    if not np.isfinite(w).all() or not np.isfinite(shift).all():
        raise ValueError("invalid keyframe network output")
    return w, shift


@dataclass(frozen=True)
class Model:
    recipe: D.Recipe
    weights: dict
    key: str = ""

    def __post_init__(self):
        shapes = schema(self.recipe)
        if set(shapes) != set(self.weights):
            raise ValueError("different keyframe network")
        safe = {}
        for k, s in shapes.items():
            a = self.weights[k]
            if (
                type(a) is not np.ndarray
                or a.shape != s
                or a.dtype != np.float64
                or not np.isfinite(a).all()
                or np.max(abs(a)) > 2000.0
                or (k == "scale" and np.min(a) < 1.0e-6)
            ):
                raise ValueError("invalid keyframe parameter " + k)
            safe[k] = np.frombuffer(a.tobytes(), dtype=float).reshape(s)
        object.__setattr__(self, "weights", MappingProxyType(safe))

    def evaluate(self, x, z=None):
        """Array replay. Forecast first, join labels in the caller."""
        p = self.recipe
        if z is None:
            z = D.prepare(x, p)
        if p.kind in D.LEARNED:
            w = self.weights
            normalized = D.normalize(z.vector, z.present, w["center"], w["scale"])
            feat = np.tanh(affine(normalized, w, "first"))
            if p.memory:
                state = np.zeros((len(feat), HIDDEN))
                for i in range(feat.shape[1]):
                    state = recurrent(feat[:, i], state, w)
                    feat[:, i] += state
            weights, shift = decode_scores(affine(feat, w, "final"), z.valid, z.yaw)
        else:
            weights = D.gains(p, z.strong)
            shift = np.zeros((*z.yaw.shape, 2))
        return D.integrate(x, z, weights, shift), weights, shift


def encode(model):
    table = {
        k: b64encode(a.astype("<f8").tobytes()).decode("ascii")
        for k, a in model.weights.items()
    }
    return (
        canonical(
            dict(
                format="keyframe-motion-1",
                scope="synthetic",
                camera=profile.PROFILE,
                recipe=asdict(model.recipe),
                weights=table,
            )
        )
        + b"\n"
    )


def decode(raw, expected):
    key = digest(raw)
    if key != expected:
        raise ValueError("different keyframe profile")
    try:
        x = parse(raw)
        q = x["recipe"]
        recipe = D.Recipe(q["kind"], q["mode"], tuple(q["gain"]))
        table = {}
        for k, shape in schema(recipe).items():
            a = np.frombuffer(b64decode(x["weights"][k], validate=True), dtype="<f8")
            table[k] = a.astype(float).reshape(shape)
        model = Model(recipe, table, key)
    except (KeyError, ValueError, TypeError, AttributeError, RecursionError) as exc:
        raise ValueError("invalid network data") from exc
    if encode(model) != raw:
        raise ValueError("different keyframe protocol or unrecognized weights")
    return model
