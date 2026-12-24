"""History-conditioned response filters and portable short-horizon prediction."""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path

import numpy as np

from response_study.predict import sequence, dense, sigmoid
from rover_dynamics.motion import integrate
from rover_replay.records import canonical, digest, parse

from . import features as F, response as R


def schema(kind):
    if kind not in F.KINDS:
        raise ValueError("response architecture")
    dims = {}
    w = F.WIDTH

    def affine(name, inputs, outputs, bias=True):
        dims[name + ".weight"] = (outputs, inputs)
        if bias:
            dims[name + ".bias"] = (outputs,)

    def gru(name, inputs):
        for tag, size in (("ih", inputs), ("hh", w)):
            dims[name + ".weight_" + tag + "_l0"] = (3 * w, size)
            dims[name + ".bias_" + tag + "_l0"] = (3 * w,)

    gru("encode", F.HISTORY)
    affine("seed", w + F.STATS, w)
    if kind == "recurrent":
        gru("step", w + F.BASIS)
        affine("project", w + F.BASIS, w)
        affine("output", w, 3)
    else:
        affine("filters", w, 3 * F.BASIS)
    if kind == "dynamic":
        affine("input", F.BASIS, w)
        affine("conditioner", w, 2 * w * len(F.LAYERS))
        for i in range(len(F.LAYERS)):
            affine(f"now.{i}", w, w)
            affine(f"then.{i}", w, w, False)
        affine("output", w, 3)
    return dims


@dataclass(frozen=True)
class State:
    conditions: F.Context
    model: Model
    state: np.ndarray
    filters: np.ndarray | None
    modulation: np.ndarray | None

    def shifted(self, x, n):
        if len(self.state) == 2 * n:
            return x
        return np.broadcast_to(x[:, None], (2, n, *x.shape[1:])).reshape(
            2 * n, *x.shape[1:]
        )

    def residual(self, x):
        n, t = x.shape[:2]
        features = np.concatenate((x, F.mirror_plan(x)))
        w = self.model.weights
        if self.model.kind == "recurrent":
            init = self.shifted(self.state, n)
            h = np.broadcast_to(init[:, None], (2 * n, t, F.WIDTH))
            y = sequence(w, "step", np.concatenate((features, h), axis=-1), init)
            z = dense(w, "project", np.concatenate((y, features), axis=-1))
            return dense(w, "output", z * sigmoid(z))
        raw = features @ self.shifted(self.filters, n)
        if self.model.kind == "dynamic":
            z = dense(w, "input", features)
            h = z * sigmoid(z)
            conditions = self.shifted(self.modulation, n)
            for i, lag in enumerate(F.LAYERS):
                z = dense(w, f"now.{i}", h)
                if t > lag:
                    z[:, lag:] += h[:, :-lag] @ w[f"then.{i}.weight"].T
                z += conditions[:, i, 0, None]
                h = h + (z * sigmoid(z)) * sigmoid(conditions[:, i, 1, None])
            raw += dense(w, "output", h)
        return raw

    def predict(self, plan):
        q = self.conditions.offer(plan)
        a, b = np.split(self.residual(q.basis), 2, axis=0)
        y = q.base + 0.5 * (a + b * F.SIGN) * F.SCALE * q.activity
        if not np.isfinite(y).all():
            raise ValueError("invalid learned translation")
        return R.Forecast(integrate(y), y)


@dataclass(frozen=True)
class Model:
    kind: str
    weights: dict
    key: str = ""

    def __post_init__(self):
        dims = schema(self.kind)
        if set(dims) != set(self.weights):
            raise ValueError("model shape")
        for name, shape in dims.items():
            a = self.weights[name]
            if (
                a.shape != shape
                or a.dtype != np.float32
                or not np.isfinite(a).all()
                or abs(a).max() > 100
            ):
                raise ValueError("response parameters")
            a.flags.writeable = False

    def condition(self, history):
        context = F.condition(history)
        x = context.history
        views = np.concatenate((x, F.mirror_history(x)))
        meta = np.concatenate((context.stats, F.reflect_stats(context.stats)))
        y = sequence(
            self.weights,
            "encode",
            views,
            np.zeros((len(views), F.WIDTH), "f4"),
            last=True,
        )
        state = np.tanh(dense(self.weights, "seed", np.column_stack((y, meta))))
        weights = mod = None
        if self.kind != "recurrent":
            weights = dense(self.weights, "filters", state).reshape(-1, F.BASIS, 3)
        if self.kind == "dynamic":
            mod = dense(self.weights, "conditioner", state).reshape(
                -1, len(F.LAYERS), 2, F.WIDTH
            )
        return State(context, self, state, weights, mod)

    @classmethod
    def load(cls, root, kind, *, pilot=False, selection=None):
        if kind not in F.KINDS:
            raise ValueError("wrong architecture")
        path = Path(root) / kind
        record = (path / "model.json").read_bytes()
        doc = parse(record)
        raw = (path / "parameters.npz").read_bytes()
        curve = (path / "epochs.json").read_bytes()
        if (
            doc["format"] != "camera-response-model-1"
            or doc["pilot"] is not pilot
            or doc["architecture"] != kind
            or doc["weights"] != digest(raw)
            or doc["epochs"] != digest(curve)
            or doc["scope"] != "synthetic"
            or not doc["selection"]
            or (selection and selection != doc["selection"])
            or canonical(doc) + b"\n" != record
        ):
            raise ValueError("invalid trained response")
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            if len(set(z.files)) != len(z.files):
                raise ValueError("duplicate coefficients")
            return cls(kind, dict(z), digest(record))
