"""Causal 100 ms uncertainty estimates for a five-second passive replay."""

from __future__ import annotations

from base64 import b64decode, b64encode
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from keyframe_motion import model as K
from rover_replay.records import canonical, digest, parse
from . import observed as O

STEPS = 50
HIDDEN = 32
QUANTILE = 0.90
METHODS = ("fixed", "elapsed", "recurrent")
FIELDS = (
    "elapsed",
    "boundary",
    "delivered",
    "age",
    "short",
    "long",
    "short_strong",
    "short_refined",
    "long_refined",
    "forward",
    "lateral",
    "turn",
    "spread",
    "slope",
    "roll_rate",
    "pitch_rate",
    "turn_rate",
    "coarse",
    "fine",
    "disagreement",
    "peak",
    "margin",
    "stereo_gap",
    "fit",
    "fraction",
    "plane_valid",
    "plane_z",
    "plane_spread",
    "plane_age",
    "carry",
    "direct",
    "prior_gap",
    "correction",
    "residual",
    "prediction",
)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def features(
    index,
    age,
    body,
    delivered,
    valid,
    strong,
    delta,
    statistics,
    plane,
    fine,
    refined,
    refinement,
    weights,
    residual,
    prediction,
    offset,
    previous,
):
    # index and age count inertial updates. No dependence on final length, pose
    # targets, future optical support, or the eventual appearance of a drive.
    fit = refinement[..., 0, :]
    good = refined[..., 0]
    diff = norm(delta[..., 0, :] - fine[..., 0, :])
    values = np.stack(
        [
            index,
            (index % 2) == 0,
            delivered,
            age,
            valid[..., 0],
            valid[..., 1],
            strong[..., 0],
            good,
            refined[..., 1],
            abs(body[..., 2]),
            abs(body[..., 3]),
            abs(body[..., 4]),
            body[..., 5],
            norm(body[..., 6:8]),
            abs(body[..., 9]),
            abs(body[..., 10]),
            abs(body[..., 11]),
            norm(delta[..., 0, :]),
            norm(fine[..., 0, :]),
            np.where(good, diff, 0.0),
            statistics[..., 0, 3],
            statistics[..., 0, 4],
            statistics[..., 0, 11],
            fit[..., O.LOCAL.index("median_error")],
            fit[..., O.LOCAL.index("fraction")],
            plane[..., 6],
            abs(plane[..., 2]),
            plane[..., 5],
            plane[..., 8],
            weights[..., 0],
            weights[..., 3:].sum(-1),
            norm(offset),
            norm(offset - previous),
            norm(residual),
            norm(prediction),
        ],
        axis=-1,
    )
    if values.shape != (*body.shape[:-1], len(FIELDS)) or not np.isfinite(values).all():
        raise ValueError("invalid radius evidence")
    return values


def sequence(x, poses, gates):
    """Unroll just the evidence exposed on each step, including predicted steps."""
    n, t, _ = poses.shape
    if t % 2 or not 2 <= t <= STEPS:
        raise ValueError("expected complete observation pairs")
    index = np.broadcast_to(np.arange(1, t + 1), (n, t))
    last = np.maximum.accumulate(np.where(x["valid"].any(-1), index, 0), axis=1)
    weights = np.zeros((n, t, 5))
    weights[:, ::2, 0] = 1.0
    weights[:, 1::2] = gates.weights
    residual = np.zeros((n, t, 2))
    residual[:, 1::2] = gates.residual
    prediction = np.zeros_like(residual)
    prediction[:, 1::2] = gates.prediction
    prediction[:, 2::2] = gates.prediction[:, :-1]
    offset = poses[..., :2] - x["pose"][..., :2]
    previous = np.concatenate([np.zeros_like(offset[:, :1]), offset[:, :-1]], axis=1)
    return features(
        index,
        index - last,
        x["body"],
        x["delivered"],
        x["valid"],
        x["strong"],
        x["delta"],
        x["statistics"],
        x["plane"],
        x["fine"],
        x["refined"],
        x["refinement"],
        weights,
        residual,
        prediction,
        offset,
        previous,
    )


def layout():
    h, d = HIDDEN, len(FIELDS)
    shapes = {
        "center": (d,),
        "scale": (d,),
        "elapsed": (STEPS,),
        "first.weight": (h, d),
        "first.bias": (h,),
        "final.weight": (1, h),
        "final.bias": (1,),
    }
    for side in ("ih", "hh"):
        shapes["cell.weight_" + side + "_l0"] = (3 * h, h)
        shapes["cell.bias_" + side + "_l0"] = (3 * h,)
    return shapes


def normalize(x, w):
    return np.clip((x - w["center"]) / w["scale"], -8.0, 8.0)


@dataclass(frozen=True)
class Scale:
    weights: dict

    def __post_init__(self):
        if set(self.weights) != set(layout()):
            raise ValueError("unexpected radius parameters")
        safe = {}
        for k, shape in layout().items():
            x = self.weights[k]
            if (
                type(x) is not np.ndarray
                or x.dtype != np.float64
                or x.shape != shape
                or not np.isfinite(x).all()
                or abs(x).max() > 1e4
                or (k in ("scale", "elapsed") and x.min() < 1e-6)
            ):
                raise ValueError("invalid radius parameter " + k)
            safe[k] = np.frombuffer(x.tobytes(), dtype=float).reshape(shape)
        object.__setattr__(self, "weights", MappingProxyType(safe))

    def advance(self, state, x):
        w = self.weights
        u = np.tanh(K.affine(normalize(x, w), w, "first"))
        updated = K.recurrent(u, state, w)
        log_m = K.affine(updated + u, w, "final")[..., 0]
        return updated, np.exp(np.clip(log_m, -9.0, 2.0))

    def predict(self, values):
        n, t, width = values.shape
        if not 1 <= t <= STEPS or width != len(FIELDS) or not np.isfinite(values).all():
            raise ValueError("invalid radius sequence")
        state = np.zeros((n, HIDDEN))
        result = np.empty((n, t))
        for j in range(t):
            state, result[:, j] = self.advance(state, values[:, j])
        return {
            "fixed": np.ones((n, t)),
            "elapsed": np.broadcast_to(self.weights["elapsed"][:t], (n, t)),
            "recurrent": result,
        }


def encode(scale):
    return (
        canonical(
            dict(
                format="precision-scale-1",
                scope="synthetic",
                steps=STEPS,
                fields=FIELDS,
                quantile=QUANTILE,
                weights={
                    k: b64encode(v.astype("<f8").tobytes()).decode("ascii")
                    for k, v in scale.weights.items()
                },
            )
        )
        + b"\n"
    )


def decode(raw, expected):
    if digest(raw) != expected:
        raise ValueError("different radius bytes")
    try:
        weights = parse(raw)["weights"]
        result = Scale(
            {
                k: np.frombuffer(b64decode(weights[k], validate=True), dtype="<f8")
                .astype(float)
                .reshape(shape)
                for k, shape in layout().items()
            }
        )
    except (KeyError, TypeError, ValueError, RecursionError) as e:
        raise ValueError("invalid radius file") from e
    if raw != encode(result):
        raise ValueError("changed radius design")
    return result


class Stream:
    """Read a corresponding filter observation and emit a radius in metres."""

    def __init__(self, model, multiplier):
        if (
            not isinstance(model, Scale)
            or type(multiplier) is not float
            or not np.isfinite(multiplier)
            or not 0 < multiplier <= 1e5
        ):
            raise ValueError("invalid radius configuration")
        self._model = model
        self._factor = multiplier
        self._state = np.zeros(HIDDEN)
        self._offset = np.zeros(2)
        self._step = self._age = 0
        self._failed = False

    def update(self, reading, obs, detail):
        if self._failed:
            raise ValueError("aborted radius stream")
        self._failed = True
        i = self._step + 1
        if (
            obs.index != i
            or reading.index != i
            or i > STEPS
            or not np.array_equal(reading.prior, obs.pose)
        ):
            raise ValueError("misaligned radius update")
        e = obs.edges
        self._age = 0 if e.valid.any() else self._age + 1
        offset = reading.pose[:2] - reading.prior[:2]
        point = features(
            i,
            self._age,
            obs.body,
            obs.delivered,
            e.valid,
            e.strong,
            e.delta,
            e.statistics,
            detail.plane,
            detail.fine,
            detail.refined,
            detail.refinement,
            reading.weights,
            reading.residual,
            reading.prediction,
            offset,
            self._offset,
        )
        self._state, value = self._model.advance(self._state, point)
        result = float(value * self._factor)
        if not np.isfinite(result) or result <= 0:
            raise ValueError("invalid radius prediction")
        self._offset = offset
        self._step = i
        self._failed = False
        return result
