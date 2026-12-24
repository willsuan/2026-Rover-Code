"""NumPy CPU execution for a trained terrain correction, independent of PyTorch."""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path

import numpy as np

from rover_replay.records import digest, parse
from rover_dynamics.motion import integrate
from rover_dynamics.predict import affine
from .linear import gate


def sigmoid(x):
    return 0.5 + 0.5 * np.tanh(0.5 * x)


def shape(vision, c, h):
    if (
        type(vision) is not bool
        or type(c) is not int
        or type(h) is not int
        or not 2 <= c <= 64
        or not 8 <= h <= 192
    ):
        raise ValueError("model dimensions")
    result = {
        "motion.weight_ih_l0": (3 * h, 12 + 6 * c if vision else 12),
        "motion.weight_hh_l0": (3 * h, h),
        "motion.bias_ih_l0": (3 * h,),
        "motion.bias_hh_l0": (3 * h,),
        "output.weight": (4, h),
        "output.bias": (4,),
    }
    if vision:
        result.update(
            {
                "patch.0.weight": (24, 30),
                "patch.0.bias": (24,),
                "patch.2.weight": (c, 24),
                "patch.2.bias": (c,),
            }
        )
    return result


@dataclass(frozen=True)
class Prediction:
    path: np.ndarray
    twist: np.ndarray
    tilt: np.ndarray
    support: np.ndarray


@dataclass(frozen=True)
class Model:
    vision: bool
    channels: int
    width: int
    state: dict[str, np.ndarray]
    base_model: str
    identity: str

    def __post_init__(self):
        expected = shape(self.vision, self.channels, self.width)
        if sorted(self.state) != sorted(expected) or any(
            a.dtype != np.float32
            or a.shape != expected[k]
            or not np.isfinite(a).all()
            or np.max(abs(a)) > 100
            for k, a in self.state.items()
        ):
            raise ValueError("terrain parameters")

    def encode(self, x):
        w = self.state
        time = np.arange(1, 21, dtype=np.float32) / 20
        fields = [
            x.dynamics,
            x.baseline,
            np.broadcast_to(time[None, :, None], x.baseline[:, :, :1].shape),
        ]
        if self.vision:
            z = x.sensors[..., 0]
            weight = x.sensors[..., 1]
            patch = np.stack([np.clip(z * 12, -2, 2) * weight, weight], axis=-1)
            signal = patch.reshape(len(patch), 20, 6, 30)
            for layer in ("patch.0.", "patch.2."):
                signal = affine(signal, w[layer + "weight"], w[layer + "bias"])
                signal *= sigmoid(signal)
            fields.append(signal.reshape(len(patch), 20, -1))
        return np.concatenate(fields, axis=2)

    def predict(self, x):
        x.validate()
        w = self.state
        h = self.width
        a = affine(self.encode(x), w["motion.weight_ih_l0"], w["motion.bias_ih_l0"])
        previous = np.zeros((len(a), h), np.float32)
        out = np.empty((len(a), 20, h), np.float32)
        for k in range(20):
            b = affine(previous, w["motion.weight_hh_l0"], w["motion.bias_hh_l0"])
            drive = a[:, k]
            z = sigmoid(drive[:, : 2 * h] + b[:, : 2 * h])
            proposal = np.tanh(drive[:, 2 * h :] + z[:, :h] * b[:, 2 * h :])
            previous = proposal + z[:, h:] * (previous - proposal)
            out[:, k] = previous
        values = affine(out, w["output.weight"], w["output.bias"])
        tilt = np.logaddexp(0.0, values[:, :, 3]) * 0.04
        observed = gate(x) if self.vision else np.zeros(tilt.shape, bool)
        delta = values[:, :, :3] * np.array([0.25, 0.15, 0.35], "f4")
        if self.vision:
            delta *= observed[:, :, None]
        twist = x.dynamics[:, :, 2:5] + delta
        path = integrate(twist)
        if self.vision:
            path = np.where(observed[:, :, None], path, x.baseline)
        if not np.isfinite(path).all() or not np.isfinite(tilt).all():
            raise ValueError("invalid terrain response")
        return Prediction(path, twist, tilt, observed)

    @classmethod
    def load(cls, folder, *, base_model):
        folder = Path(folder)
        raw = (folder / "model.json").read_bytes()
        spec = parse(raw)
        data = (folder / "weights.npz").read_bytes()
        if (
            spec["format"] != "wheel-terrain-1"
            or spec["scope"] != "synthetic"
            or spec["base_model"] != base_model
            or spec["weights"] != digest(data)
            or sorted(spec["data"]) != ["dev", "fit"]
        ):
            raise ValueError("terrain manifest or base model")
        recipe = spec["recipe"]
        params = (recipe["vision"], recipe["channels"], recipe["width"])
        expected = shape(*params)
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            if sorted(z.files) != sorted(expected):
                raise ValueError("terrain arrays")
            state = {k: z[k] for k in expected}
        return cls(*params, state, base_model, digest(raw))
