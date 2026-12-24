"""Fixed-shape CPU reader for the metric filter. No learning framework required."""

from __future__ import annotations
from base64 import b64encode, b64decode
from dataclasses import asdict, dataclass
from types import MappingProxyType
import numpy as np

from keyframe_motion import model as K, profile as earlier
from rover_replay.records import canonical, digest, parse
from visual_motion import profile
from . import fusion as F

HIDDEN = 64


def outputs(p):
    return 5 + int(p.stacked) + 2 * int(p.residual) + 2 * int(p.name != "hold")


def schema(p):
    if not p.learned:
        return {}
    h = HIDDEN
    d = F.WIDTH
    result = {
        "center": (d,),
        "scale": (d,),
        "first.weight": (h, d),
        "first.bias": (h,),
        "final.weight": (outputs(p), h),
        "final.bias": (outputs(p),),
    }
    if p.memory:
        for t in ("ih", "hh"):
            result["cell.weight_" + t + "_l0"] = (3 * h, h)
            result["cell.bias_" + t + "_l0"] = (3 * h,)
    return result


def normalize(v, center, scale):
    return np.clip((v - center) / scale, -6.0, 6.0)


def decode_gates(p, x, out):
    valid = x.valid
    usable = valid.any(-1, keepdims=True)
    edge = np.concatenate([np.ones_like(usable), valid], axis=-1)
    if p.stacked:
        edge = np.concatenate([edge, usable], axis=-1)
    n = edge.shape[-1]
    logits = np.where(edge, out[..., :n], -np.inf)
    a = np.exp(logits - logits.max(-1, keepdims=True))
    a /= a.sum(-1, keepdims=True)
    m = a[..., :5].copy()
    delta = np.zeros_like(x.bias)
    if p.residual:
        limit = (F.LIMIT / np.sqrt(2.0)) * m[..., 1:].sum(-1, keepdims=True)
        delta = limit * F.K.rotate(np.tanh(out[..., n : n + 2]), x.yaw)
        n += 2
    if p.stacked:
        fallback = a[..., 5:6]
        m[..., :3] += fallback * x.earlier
        delta += fallback * x.bias
    if p.name == "hold":
        change = np.zeros_like(delta)
    else:
        tau = K.sigmoid(out[..., n]) * valid[..., 2]
        gain = K.sigmoid(out[..., n + 1])
        change = F.trend(x, tau, gain)
    return F.Gates(m, delta, change)


@dataclass(frozen=True)
class Model:
    recipe: F.Recipe
    weights: dict
    key: str = ""

    def __post_init__(self):
        specs = schema(self.recipe)
        if set(self.weights) != set(specs):
            raise ValueError("different precision model")
        values = {}
        for k, shape in specs.items():
            a = self.weights[k]
            if (
                type(a) is not np.ndarray
                or a.shape != shape
                or a.dtype != np.float64
                or not np.isfinite(a).all()
                or np.max(abs(a)) > 10000.0
                or (k == "scale" and np.min(a) < 1.0e-6)
            ):
                raise ValueError("invalid parameter " + k)
            values[k] = np.frombuffer(a.tobytes(), dtype=float).reshape(shape)
        object.__setattr__(self, "weights", MappingProxyType(values))

    def evaluate(self, raw):
        p = self.recipe
        x = F.prepare(raw, p)
        if not p.learned:
            gates = F.conventional(p, x)
        else:
            w = self.weights
            obs = normalize(x.vector, w["center"], w["scale"])
            v = np.tanh(K.affine(obs, w, "first"))
            if p.memory:
                h = np.zeros((len(v), HIDDEN))
                for t in range(v.shape[1]):
                    h = K.recurrent(v[:, t], h, w)
                    v[:, t] += h
            gates = decode_gates(p, x, K.affine(v, w, "final"))
        return F.integrate(raw["pose"], x, gates), gates


def encode(model):
    weights = {
        k: b64encode(v.astype("<f8").tobytes()).decode("ascii")
        for k, v in model.weights.items()
    }
    return (
        canonical(
            dict(
                format="precision-motion-1",
                scope="synthetic",
                rig=profile.PROFILE,
                earlier=earlier.PROFILE if model.recipe.stacked else None,
                recipe=asdict(model.recipe),
                weights=weights,
            )
        )
        + b"\n"
    )


def decode(raw, expected):
    if digest(raw) != expected:
        raise ValueError("changed precision checkpoint")
    try:
        doc = parse(raw)
        recipe = F.Recipe(**doc["recipe"])
        weights = {}
        for k, s in schema(recipe).items():
            blob = b64decode(doc["weights"][k], validate=True)
            weights[k] = np.frombuffer(blob, dtype="<f8").astype(float).reshape(s)
        result = Model(recipe, weights, expected)
    except (KeyError, ValueError, TypeError, AttributeError, RecursionError) as exc:
        raise ValueError("invalid precision checkpoint") from exc
    if encode(result) != raw:
        raise ValueError("different precision protocol")
    return result
