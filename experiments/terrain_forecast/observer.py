"""Offline many-plan observer for the synthetic stereo fixture.

A snapshot identifies the local motion response and projects one disparity
frame. Candidate trajectories reuse both. This interface cannot send actions.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path

import numpy as np

from rover_dynamics.observations import History, check
from rover_dynamics.predict import Context, Model as Motion
from rover_replay.records import canonical, digest, parse, seal

from .dataset import Driving
from .linear import Correction
from .predict import Model as Wheel
from .preview import Preview, preview
from .tracks import tracks


class NumPy:
    project = staticmethod(preview)
    sample = staticmethod(tracks)


@dataclass(frozen=True)
class Linear:
    """A deployable correction without any training or evaluation observations."""

    rule: Correction
    base_model: str
    identity: str

    @classmethod
    def load(cls, source, *, base_model):
        path = Path(source)
        raw = (path / "model.json").read_bytes()
        config = parse(raw)
        blob = (path / "coefficients.npy").read_bytes()
        if (
            config["format"] != "linear-wheel-1"
            or config["scope"] != "synthetic"
            or config["base_model"] != base_model
            or config["coefficients"] != digest(blob)
            or type(config["vision"]) is not bool
            or config["partition"] != "fit"
        ):
            raise ValueError("linear model manifest")
        data = np.load(io.BytesIO(blob), allow_pickle=False)
        vision = config["vision"]
        if (
            data.dtype != np.float64
            or data.shape != ((61 if vision else 19) * 4, 3)
            or not np.isfinite(data).all()
        ):
            raise ValueError("linear model parameters")
        return cls(Correction(data, vision), base_model, digest(raw))


def export_linear(data, target, *, vision=True, ridge=1e-6):
    rule = Correction.fit(data, vision=vision, ridge=ridge)
    target = Path(target)
    buf = io.BytesIO()
    np.save(buf, rule.coefficients, allow_pickle=False)
    blob = buf.getvalue()
    meta = dict(
        format="linear-wheel-1",
        scope="synthetic",
        base_model=data.base_model,
        coefficients=digest(blob),
        vision=vision,
        ridge=ridge,
        partition=data.split,
        manifest=data.fingerprint,
    )
    target.mkdir(parents=True, exist_ok=False)
    seal(target / "coefficients.npy", blob)
    seal(target / "model.json", canonical(meta) + b"\n")
    return Linear.load(target, base_model=data.base_model)


@dataclass(frozen=True)
class Outlook:
    path: np.ndarray
    prior: np.ndarray
    support: np.ndarray  # fraction of 15 samples per interval and tire
    reason: str  # one reason for a missing frame or failed global fit
    model: str
    tilt: np.ndarray | None

    @property
    def unsupported(self):
        """No wheel sample in view anywhere along this proposed trajectory."""
        return ~np.any(self.support, axis=(1, 2))


@dataclass(frozen=True)
class Observer:
    base_model: str
    context: Context
    terrain: Preview
    backend: object

    @classmethod
    def capture(cls, motion: Motion, history: History, disparity, *, backend=NumPy):
        if len(history.actions) != 1:
            raise ValueError("single historical context required")
        context = motion.condition(history)
        surface = backend.project(disparity)
        return cls(motion.identity, context, surface, backend)

    def inputs(self, plans):
        if (
            not isinstance(plans, np.ndarray)
            or plans.ndim != 3
            or plans.shape[1:] != (20, 2)
            or not 1 <= len(plans) <= 256
        ):
            raise ValueError("expected up to 256 plans of 20 intervals")
        check("candidate controls", plans, (len(plans), 20, 2), 1.200001)
        result = self.context.predict(plans)
        path = result.path.astype(np.float32)
        signals = np.concatenate(
            (plans, result.twist, result.measured), axis=-1, dtype=np.float32
        )
        samples = self.backend.sample(self.terrain.field[None], path)
        return Driving(
            samples, signals, path, np.full(len(path), not self.terrain.reason)
        )

    def forecast(self, plans, model: Linear | Wheel):
        if (
            not isinstance(model, (Linear, Wheel))
            or model.base_model != self.base_model
        ):
            raise ValueError("incompatible motion and terrain models")
        x = self.inputs(plans)
        # The selected model validates the entire input before use.
        if isinstance(model, Linear):
            path = model.rule.predict(x)
            tilt = None
        else:
            p = model.predict(x)
            path = p.path
            tilt = p.tilt
        return Outlook(
            path,
            x.baseline,
            (x.sensors[..., 1] > 0).mean((-1, -2)),
            self.terrain.reason,
            model.identity,
            tilt,
        )


def main():
    import argparse
    from .dataset import load

    p = argparse.ArgumentParser(description="Freeze the fitted stereo ridge correction")
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    print(export_linear(load(a.cache, "fit"), a.output).identity)


if __name__ == "__main__":
    main()
