"""One forward pass per 100 ms interval. No simulator, training or control imports."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
import math
import numpy as np

from rover_replay import local_motion as L
from rover_replay.geometry import Pose
from rover_replay.records import parse, digest, natural
from wheel_localization import signals as S, model as W
from . import evidence as E, fusion as F, optical as O, imu


@lru_cache(maxsize=1)
def local_identity():
    raw = files("rover_replay").joinpath("profiles", "local-motion-1.json").read_bytes()
    if digest(raw) != L.PROFILE:
        raise ValueError("changed local reader")
    return parse(raw)["reader"]


@dataclass(frozen=True, slots=True)
class Motion:
    block: int
    pose: Pose
    velocity: tuple[float, float]
    yaw_rate: float
    scale: float | None
    local: tuple[float, float]
    available: tuple[bool, ...]
    weights: tuple[tuple[float, float], ...] | None

    @property
    def missing(self):
        return not any(self.available)


class Reader:
    """Consume a calibrated block exactly once. Invalid input aborts this drive."""

    def __init__(self, layout, method, model=None):
        if layout not in E.MODES or method not in F.METHODS:
            raise ValueError("motion configuration")
        if method in F.TRAINED:
            if type(model) is not F.Model or model.name != method:
                raise ValueError("missing camera model")
        elif model is not None:
            raise ValueError("unexpected camera model")
        self.layout = layout
        self.method = method
        self._local = L.Reader(layout)
        self._nominal = L.Reader(layout, "average") if method == "nominal" else None
        self._model = model
        self._past = (
            tuple(deque(maxlen=d) for d in F.layers(method))
            if method in F.NETWORKS
            else ()
        )
        self._count = 0
        self._pose = Pose(0.0, 0.0, 0.0)
        self._failed = False

    def _once(self, b):
        w = self._model.weights
        # Only retain layer inputs that an outstanding delay still needs.
        h = W.unit(b.features[0, 0] @ w["embed.weight"].T + w["embed.bias"])
        for i, trail in enumerate(self._past):
            z = h @ w[f"base.{i}.weight"].T + w[f"base.{i}.bias"]
            if len(trail) == trail.maxlen:
                z += trail[0] @ w[f"memory.{i}.weight"].T
            trail.append(h)
            h = h + 0.65 * W.unit(z)
        score = h @ w["read.weight"].T + w["read.bias"]
        return F.decode(self.method, b, score[None, None])

    def feed(self, index, commands, encoder_rates, omega, images, quality):
        if self._failed:
            raise ValueError("aborted drive")
        self._failed = True
        if natural(index, 1, L.MAX_BLOCKS) != self._count + 1:
            raise ValueError("out of sequence")
        local = self._local.feed(commands, encoder_rates, omega)

        def vector(x):
            return np.asarray(x, np.float32)[None, None]

        r = S.Evidence(
            self.layout, vector(commands), vector(encoder_rates), vector(omega)
        )
        local_estimate = W.Estimate(
            vector([local.forward, local.lateral]), vector(local.spread)
        )
        if type(images) is not np.ndarray or type(quality) is not np.ndarray:
            raise ValueError("optical evidence")
        view = E.View(r, images[None, None], quality[None, None])
        b = E.prepare(view, local_estimate)
        if self.method in F.NETWORKS:
            pred = self._once(b)
        elif self.method == "constant":
            pred = self._model(b)
        elif self.method == "nominal":
            # The command baseline requires its FIR history, unlike a batch of length one.
            base = self._nominal.feed(commands, encoder_rates, omega)
            pred = F.Prediction(vector([base.forward, base.lateral]))
        else:
            pred = F.geometry(self.method, b, view)
        vx, vy = map(float, pred.velocity[0, 0])
        p = self._pose
        turn = local.turn * S.DT
        a = p.yaw + turn / 2
        c, s = math.cos(a), math.sin(a)
        self._pose = Pose(
            p.x + S.DT * (c * vx - s * vy), p.y + S.DT * (s * vx + c * vy), p.yaw + turn
        )
        self._count = index
        result = Motion(
            index,
            self._pose,
            (vx, vy),
            local.turn,
            float(pred.scale[0, 0]) if pred.scale is not None else None,
            (local.forward, local.lateral),
            tuple(map(bool, b.valid[0, 0, 1:])),
            tuple(tuple(map(float, row)) for row in pred.weights[0, 0])
            if pred.weights is not None
            else None,
        )
        self._failed = False
        return result


@dataclass(frozen=True, slots=True)
class Output:
    motion: Motion
    optical: O.Report
    summary: np.ndarray


class Track:
    """Synchronized, zero-corrected exposure windows from a recorded trial.

    All five requests were completed. A None exposure is a known camera
    dropout. Never bridge images across missing endpoints. A gap in the
    required inertial observations invalidates this track permanently.
    """

    def __init__(self, layout, method, mount, rest_up, first, model=None):
        self._attitude = imu.Attitude(rest_up)
        self._observer = O.Observer(mount)
        self._observer.start(first)
        self._reader = Reader(layout, method, model)
        self._width = len(L.LOCATIONS[layout])
        self._prior = None
        self._failed = False

    def update(self, index, commands, wheels, rates, current):
        if self._failed:
            raise ValueError("aborted drive")
        self._failed = True
        S.finite(commands, (S.BLOCK, 2), 1.20001)
        if self._width:
            S.finite(wheels, (S.BLOCK + 1, self._width), 80)
            if self._prior is not None and not np.array_equal(wheels[0], self._prior):
                raise ValueError("wheel rate discontinuity")
            self._prior = wheels[-1].copy()
            mean = 0.5 * (wheels[1:] + wheels[:-1]).mean(0)
        else:
            if wheels is not None:
                raise ValueError("unexpected encoder channels")
            mean = np.empty(0)
        delta = self._attitude.advance(rates)
        image = self._observer.observe(index, current, delta)
        raw = np.concatenate(
            (commands.mean(axis=0), mean, [delta.angle / S.DT])
        ).astype("f4")
        motion = self._reader.feed(
            index,
            tuple(map(float, raw[:2])),
            tuple(map(float, raw[2:-1])),
            float(raw[-1]),
            image.solutions,
            image.quality,
        )
        self._failed = False
        return Output(motion, image, raw)
