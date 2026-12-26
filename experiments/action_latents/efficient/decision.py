"""Decision traces and uncertainty for a single historical seven-way forecast.

No hardware interfaces. Thresholds are read from an independently sealed
calibration with both development choices locked before its creation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from contact_study import screen
from rover_replay.records import canonical, digest, parse
from .. import assessment, portable
from . import inputs

# A second, more conservative comparison. Never alter a calibrated threshold.
MARGIN = 2.0e-6
NAMES = ("student", "small", "sadl", "ensemble", "no_wheels", "paired")


@dataclass(frozen=True)
class Result:
    support: np.ndarray
    geometry: np.ndarray
    risk: np.ndarray
    admitted: np.ndarray
    selected: dict
    radii_m: np.ndarray

    @property
    def disposition(self):
        if not self.support.any():
            return "no_image_support"
        if not self.geometry.any():
            return "geometry_veto"
        if not self.admitted.any():
            return "risk_veto"
        return "simulation_choices"


@dataclass(frozen=True)
class Gate:
    name: str
    height: screen.Threshold
    strike: screen.Threshold
    radius: float

    def __post_init__(self):
        if (
            self.name not in NAMES
            or self.height.percent not in screen.LEVELS
            or self.strike.percent != self.height.percent
            or self.strike.positive_groups != self.height.positive_groups
            or type(self.radius) is not float
            or not math.isfinite(self.radius)
            or self.radius < 0
        ):
            raise ValueError("incompatible calibration panel")

    @classmethod
    def load(cls, path: Path, expected: str, video: str, name: str, *, level=1):
        if type(level) is not int or level not in screen.LEVELS or name not in NAMES:
            raise ValueError("unknown model or level")
        if len(video) != 64 or any(c not in "0123456789abcdef" for c in video):
            raise ValueError("video selection digest")
        data = path.read_bytes()
        if digest(data) != expected:
            raise ValueError("changed calibration")
        full = parse(data)
        selection = digest(canonical(dict(primary=portable.PRIMARY, video=video)))
        if (
            canonical(full) != data
            or full["version"] != "action-calibration-1"
            or full["selection"] != selection
            or set(full["calibration"]) != {"clean", "no_wheels"}
        ):
            raise ValueError("calibration decisions")
        panel = full["calibration"]["no_wheels" if name == "no_wheels" else "clean"][
            "thresholds"
        ]
        model = panel["models"][name]
        width = model["radius"]
        if (
            type(width["n"]) is not int
            or width["n"] != 3072
            or width["rank"] != math.ceil(0.9 * (width["n"] + 1))
            or width["relative"] is not (name == "ensemble")
        ):
            raise ValueError("trajectory calibration")
        height = screen.Threshold(**panel["geometry"][str(level)])
        risk = screen.Threshold(**model["levels"][str(level)])
        if height.percent != level or height.positive_groups > width["n"]:
            raise ValueError("wrong threshold")
        return cls(name, height, risk, width["q"])

    def apply(self, review: portable.Review, *, margin=False):
        """A missing or empty screen never becomes a fallback plan."""
        if type(margin) is not bool:
            raise ValueError("margin flag")
        f = review.forecast.check(1)
        if (f.scale is not None) != (self.name == "ensemble") or (f.policy is None) != (
            self.name == "paired"
        ):
            raise ValueError("forecast family")
        support = review.supported[None]
        height = self.height.admitted(review.strip[None], support)
        risk = self.strike.admitted(f.probability, support)
        if margin:
            risk &= f.probability.astype(float) + MARGIN < self.strike.value
        mask = height & risk
        selected = {k: assessment.decide(v, mask)[0] for k, v in f.ranks().items()}
        radii = (
            np.full((7, 4), self.radius)
            if f.scale is None
            else f.scale[0].astype(float) * self.radius
        )
        return Result(support[0], height[0], risk[0], mask[0], selected, radii)


@dataclass(frozen=True)
class Baseline:
    """The previous paired path, without evaluating the extra forecasts."""

    reader: object

    def inspect(self, obs, stamps):
        portable.check(obs, stamps, wheels=True)
        row = self.reader.inspect(**obs)
        prior = np.concatenate(
            (
                row["paired"][:, 4::5],
                row["slip_prior"][:, 4::5, None],
                row["tilt_prior"].reshape(7, 4, 5).max(2, keepdims=True),
            ),
            axis=-1,
        )
        out = assessment.Forecast(prior[None], row["risk"][None])
        return portable.Review(
            out, row["support"], np.clip(0.5 * row["link"], 0.0, 1.0)
        )


@dataclass(frozen=True)
class Trial:
    """Tie the named fit, sensing path and specific calibration together."""

    replay: portable.Replay | Baseline
    gate: Gate

    def __post_init__(self):
        if isinstance(self.replay, Baseline):
            if self.gate.name != "paired":
                raise ValueError("baseline threshold")
        else:
            names = (
                ("sadl", "second", "third")
                if self.gate.name == "ensemble"
                else (self.gate.name,)
            )
            if tuple(m.name for m in self.replay.members) != names:
                raise ValueError("threshold for different predictor")

    @classmethod
    def load(
        cls,
        models,
        reference,
        calibration,
        identity,
        video,
        name,
        *,
        accelerated=True,
        level=1,
    ):
        gate = Gate.load(calibration, identity, video, name, level=level)
        if name == "paired":
            reader = (
                inputs.Reader.load(reference)
                if accelerated
                else portable.Reader.load(reference, native=True)
            )
            replay = Baseline(reader)
        else:
            replay = (
                inputs.load(models, name, reference)
                if accelerated
                else portable.Replay.load(models, name, reference, native=True)
            )
        return cls(replay, gate)

    def evaluate(self, sample, stamps, *, margin=False):
        pred = self.replay.inspect(sample, stamps)
        return pred, self.gate.apply(pred, margin=margin)
