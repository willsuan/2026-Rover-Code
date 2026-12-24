"""Pure NumPy, no autodiff or serialized Python objects at replay time."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import io

import numpy as np

from rover_replay.records import digest, parse

from .actuator import Actuator
from .context import Context, Inputs
from .dataset import SOURCES, STEPS
from .kinematics import Reference, integrate


def _reference(cfg, *, bounded):
    item = cfg["actuator"]
    actuator = Actuator(**item) if item is not None else None
    beta = np.asarray(cfg["coefficients"], dtype=float)
    if (
        beta.shape != (9, 3)
        or not np.isfinite(beta).all()
        or cfg["nonlinear"] is not True
        or not 0 < cfg["scale"] < 100
        or type(cfg["delay"]) is not int
        or not 0 <= cfg["delay"] < STEPS
        or not 0 <= cfg["tau"] <= 2
        or bounded != (actuator is not None)
        or actuator is not None
        and (
            actuator.delay != cfg["delay"]
            or actuator.tau != cfg["tau"]
            or type(actuator.coupled) is not bool
            or min(actuator.tau, actuator.cap, actuator.rate) <= 0
        )
    ):
        raise ValueError("response parameters")
    return Reference(cfg["scale"], cfg["delay"], cfg["tau"], True, beta, actuator)


def restore(name, raw):
    if (
        raw["name"] != name
        or name not in SOURCES
        or not 0.1 <= raw["speed"] <= 20
        or not 0.1 <= raw["turn"] <= 20
    ):
        raise ValueError("context")
    return Context(
        name,
        _reference(raw["nominal"], bounded=False),
        _reference(raw["bounded"], bounded=True),
        raw["speed"],
        raw["turn"],
    )


def shapes(width):
    if type(width) is not int or not 4 <= width <= 256:
        raise ValueError("hidden size")
    channels = 17 + len(SOURCES)
    return {
        "initial.weight": (width, channels),
        "initial.bias": (width,),
        "core.weight_ih_l0": (3 * width, channels),
        "core.bias_ih_l0": (3 * width,),
        "core.weight_hh_l0": (3 * width, width),
        "core.bias_hh_l0": (3 * width,),
        "decode.0.weight": (width, width),
        "decode.0.bias": (width,),
        "decode.2.weight": (5, width),
        "decode.2.bias": (5,),
    }


def _sigmoid(x):
    return 0.5 + 0.5 * np.tanh(x * 0.5)


def _linear(x, weight, bias):
    # Flatten trajectory and batch axes into one matrix operation. NumPy's
    # multidimensional dot would instead dispatch many small vector products.
    y = np.dot(x.reshape(-1, x.shape[-1]), weight.T)
    y += bias
    return y.reshape(*x.shape[:-1], -1)


def rollout(params, inputs: Inputs):
    """Evaluate the reset, update and candidate gates in the trained order."""
    p, x = params, inputs.features
    h = np.tanh(_linear(x[:, 0], p["initial.weight"], p["initial.bias"]))
    drive = _linear(x, p["core.weight_ih_l0"], p["core.bias_ih_l0"])
    state = np.empty((*x.shape[:2], h.shape[-1]), dtype=np.float32)
    n = h.shape[-1]
    for k in range(STEPS):
        recurrent = _linear(h, p["core.weight_hh_l0"], p["core.bias_hh_l0"])
        u = drive[:, k]
        gates = _sigmoid(u[:, : 2 * n] + recurrent[:, : 2 * n])
        proposal = np.tanh(u[:, 2 * n :] + gates[:, :n] * recurrent[:, 2 * n :])
        h = proposal + gates[:, n:] * (h - proposal)
        state[:, k] = h
    a = _linear(state, p["decode.0.weight"], p["decode.0.bias"])
    corrections = _linear(a * _sigmoid(a), p["decode.2.weight"], p["decode.2.bias"])
    corrections *= inputs.gate[:, :, None]
    twist = (inputs.baseline + corrections[:, :, :3]) * inputs.scales[:, None, :]
    return integrate(twist.astype(float)), inputs.wheel + corrections[:, :, 3:]


@dataclass(frozen=True)
class Model:
    context: dict[str, Context]
    state: dict[str, np.ndarray]
    identity: str
    recipe: dict

    def predict(self, name, q):
        context = self.context[name]
        return rollout(self.state, context.prepare(q))[0]

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        spec = (folder / "model.json").read_bytes()
        manifest = parse(spec)
        weights = (folder / "weights.npz").read_bytes()
        if (
            manifest["scope"] != "offline"
            or manifest["format"] != "rover-motion-gru-1"
            or not manifest["sources"]
            or set(manifest["context"]) != set(manifest["sources"])
            or any(
                k not in SOURCES or v != SOURCES[k][1]
                for k, v in manifest["sources"].items()
            )
            or digest(weights) != manifest["sha256"]
        ):
            raise ValueError("motion model manifest or weights")
        dims = shapes(manifest["recipe"]["width"])
        with np.load(io.BytesIO(weights), allow_pickle=False) as data:
            if sorted(data.files) != sorted(dims):
                raise ValueError("parameter layout")
            state = {k: data[k] for k in dims}
        for k, v in state.items():
            if v.shape != dims[k] or v.dtype != np.float32 or not np.isfinite(v).all():
                raise ValueError("invalid parameter array")
        context = {k: restore(k, v) for k, v in manifest["context"].items()}
        return cls(context, state, digest(spec), manifest["recipe"])
