"""One-start, seven-alternative CPU replay without PyTorch or a simulator.

The public entry point takes an observation bundle with a declared simulated
clock. No reference states, images of future drives or training targets enter
the predictor. This is an offline reader for one fixed command menu.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
from types import MappingProxyType

import numpy as np

from rover_replay.records import parse, digest, canonical
from terrain_forecast.decisions import GOALS
from terrain_forecast.fork import STEERING
from terrain_forecast.sensor import SHAPE
from . import assessment as a
from .observe import Reader

ROOT = Path(__file__).parent
FAMILY = ("small", "student", "sadl", "second", "third", "no_wheels")
PRIMARY = "462980696e02bb7885f2052ccaa308bca6c6eb4f83e3e41e4be96995c130c6d1"
RATES = np.array([3, 3, 4] + [0.42] * 6, dtype=np.float32)
TURNS = np.array(STEERING)[:, None] * np.repeat([1.0, 0.65, -0.35, -0.45], 5)
STAMP = dict(
    images=[-1500, -1000, -500, 0],
    disparity=0,
    rate_end=list(range(-1900, 1, 100)),
    past_start=list(range(-2000, 0, 100)),
    plan_start=list(range(0, 2000, 100)),
)
FIELDS = dict(
    video=("u1", (4, 60, 96, 3)),
    disparity=("<u2", SHAPE),
    gyro=("<f4", (20,)),
    past=("<f4", (20, 2)),
    encoder=("<f4", (20, 6)),
    plans=("<f4", (7, 20, 2)),
)


def check_menu(plans):
    """Canonical order, common nominal speed, saturation and constant phases."""
    if plans.shape != (7, 20, 2) or not np.isfinite(plans).all():
        raise ValueError("seven finite plans")
    speed = plans[3, :, 0].astype(float)
    if np.any((speed < 0.49 - 1.0e-6) | (speed > 0.87 + 1.0e-6)) or np.any(
        np.ptp(speed.reshape(4, 5), axis=1) > 0
    ):
        raise ValueError("unsupported speed profile")
    expected = np.stack((speed - TURNS, speed + TURNS), -1)
    expected /= np.maximum(1.0, np.max(np.abs(expected), axis=2, keepdims=True) / 0.95)
    if np.max(np.abs(expected - plans)) > 2e-7:
        raise ValueError("expected the original seven steering schedules")


def check(inputs, stamps, *, wheels):
    if canonical(stamps) != canonical(STAMP):
        raise ValueError("clock association")
    if set(inputs) != set(FIELDS) - (set() if wheels else {"encoder"}):
        raise ValueError("wrong observation fields")
    for field, x in inputs.items():
        dtype, shape = FIELDS[field]
        if (
            not isinstance(x, np.ndarray)
            or x.dtype != np.dtype(dtype)
            or x.shape != shape
            or not np.isfinite(x).all()
        ):
            raise ValueError("bad observation " + field)
    check_menu(inputs["plans"])


def source_id(name):
    raw = (ROOT / "locks/primary.json").read_bytes()
    if digest(raw) != PRIMARY or name not in FAMILY:
        raise ValueError("unknown model family")
    return parse(raw)["models"][name]


def sigmoid(x):
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


@dataclass(frozen=True)
class Predictor:
    name: str
    weights: dict
    goal: np.ndarray

    @classmethod
    def load(cls, root, name="student"):
        """Only a pinned synthetic fit is accepted. The teacher stays on disk."""
        identity = source_id(name)
        folder = Path(root) / name
        metadata = (folder / "selection.json").read_bytes()
        if digest(metadata) != identity:
            raise ValueError("changed fit")
        desc = parse(metadata)
        blob = (folder / "weights.npz").read_bytes()
        if len(blob) > 4_000_000 or digest(blob) != desc["weights"]:
            raise ValueError("changed parameters")
        weights = {}
        with np.load(io.BytesIO(blob), allow_pickle=False) as bundle:
            for key in bundle.files:
                if not key.startswith("world."):
                    continue
                x = bundle[key]
                if x.dtype != np.float32 or not np.isfinite(x).all():
                    raise ValueError("numeric parameters")
                x.flags.writeable = False
                weights[key[6:]] = x
        if sum(x.size for x in weights.values()) != desc["recipe"]["parameters"] + 17:
            raise ValueError("wrong parameter inventory")
        partial = cls(name, MappingProxyType(weights), None)
        keys = partial.dense("goal", GOALS.astype("f"))
        keys.flags.writeable = False
        return cls(name, partial.weights, keys)

    @property
    def wheels(self):
        return self.name != "no_wheels"

    def linear(self, key, x):
        return x @ self.weights[key + ".weight"].T + self.weights[key + ".bias"]

    def norm(self, key, x):
        centered = x - x.mean(axis=-1, keepdims=True)
        scale = np.sqrt(np.mean(centered * centered, axis=-1, keepdims=True) + 1.0e-5)
        return (
            centered / scale * self.weights[key + ".weight"]
            + self.weights[key + ".bias"]
        )

    def dense(self, key, x):
        return self.linear(key + ".2", silu(self.linear(key + ".0", x)))

    def project(self, key, x):
        return silu(self.norm(key + ".1", self.linear(key + ".0", x)))

    def context(self, row):
        h = row["history"]
        samples = h[4::5]
        readings = np.concatenate((samples[:, 3:], samples[:, 2:3]), axis=1)
        frames = (row["camera"].astype("f") - 128.0) / 64.0
        tiles = frames.reshape(4, 5, 3, 8, 3, 3).mean((2, 4)).reshape(4, 120)
        features = self.dense("sense.appearance", tiles)
        raw = np.concatenate((features, readings * self.weights["sense.scale"]), axis=1)
        enc = self.dense("sense.encoder", raw)
        vis = self.linear("sense.project.1", self.norm("sense.project.0", enc))
        memory = self.dense("memory", (h * RATES).ravel())
        grid = self.dense("map", row["terrain"].ravel())
        return self.project("fusion", np.concatenate((memory, grid, vis.ravel())))

    def direct(self, context, plans):
        speeds = plans[:, 4::5].mean(axis=(0, 2))
        context = np.broadcast_to(
            np.concatenate((context, speeds)), (len(GOALS), len(context) + 4)
        )
        vote = self.dense("actor", np.concatenate((context, self.goal), axis=1))
        weight = np.exp(vote - vote.max(-1, keepdims=True))
        return weight / weight.sum(-1, keepdims=True)

    def sequence(self, segments, initial):
        """Reset after hidden projection, matching the trained GRU cell."""
        w = self.weights
        projected = (
            segments @ w["predict.weight_ih_l0"].T + w["predict.bias_ih_l0"]
        ).reshape(7, 4, 3, -1)
        t = w["predict.weight_hh_l0"].T
        b = w["predict.bias_hh_l0"]
        state = np.broadcast_to(initial, (7, len(initial)))
        trajectory = np.empty((7, 4, len(initial)), dtype="f")
        for i in range(4):
            recurrent = (state @ t + b).reshape(7, 3, -1)
            gate = sigmoid(projected[:, i, :2] + recurrent[:, :2])
            proposed = np.tanh(projected[:, i, 2] + gate[:, 0] * recurrent[:, 2])
            state = proposed + gate[:, 1] * (state - proposed)
            trajectory[:, i] = state
        return trajectory

    def forward(self, row):
        """Inputs are trusted internal reader outputs for one checked menu."""
        context = self.context(row)
        local = self.dense("leg", row["timeline"].astype("f")).reshape(7, 4, -1)
        prior = np.concatenate(
            (
                row["paired"][:, 4::5],
                row["slip_prior"][:, 4::5, None],
                row["tilt_prior"].reshape(7, 4, 5).max(2, keepdims=True),
            ),
            axis=2,
        )
        p = (
            row["risk"].astype("f").clip(1.0e-5, 1.0 - 1.0e-5)
            if self.wheels
            else np.full(7, 0.05, "f")
        )
        logit = np.log(p / (1.0 - p))
        terms = np.concatenate(
            (
                local,
                row["plans"].reshape(7, 4, 10),
                prior * self.weights["scale"],
                np.broadcast_to(0.2 * logit[:, None, None], (7, 4, 1)),
            ),
            axis=2,
        )
        steps = self.sequence(self.project("segment", terms), context)
        latent = self.dense("latent", steps)
        state = np.concatenate((steps, latent), axis=2)
        physical = prior + self.dense("motion", state) * self.weights["deltas"]
        risk = sigmoid(
            (logit + self.dense("contact", state[:, -1])[:, 0]).astype(float)
        )
        search = self.goal @ self.dense("key", latent.reshape(7, 96)).T
        policy = self.direct(context, row["plans"])
        return a.Forecast(physical[None], risk[None], policy[None], search[None]).check(
            1
        )


@dataclass(frozen=True)
class Review:
    forecast: a.Forecast
    supported: np.ndarray
    strip: np.ndarray

    def __post_init__(self):
        self.forecast.check(1)
        if (
            self.supported.shape != (7,)
            or self.supported.dtype != np.bool_
            or self.strip.shape != (7,)
            or not np.isfinite(self.strip).all()
        ):
            raise ValueError("invalid geometric observations")


@dataclass(frozen=True)
class Replay:
    reader: Reader
    members: tuple[Predictor, ...]

    @classmethod
    def load(
        cls,
        models=ROOT / "models",
        name="student",
        reference=ROOT / "reference",
        *,
        native=False,
    ):
        names = ("sadl", "second", "third") if name == "ensemble" else (name,)
        return cls(
            Reader.load(reference, native=native),
            tuple(Predictor.load(models, k) for k in names),
        )

    def inspect(self, inputs, stamps):
        check(inputs, stamps, wheels=self.members[0].wheels)
        row = self.reader.inspect(**inputs)
        pred = [m.forward(row) for m in self.members]
        out = a.ensemble(pred) if len(pred) > 1 else pred[0]
        return Review(out, row["support"], np.clip(0.5 * row["link"], 0.0, 1.0))
