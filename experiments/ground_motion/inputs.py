"""Measurement-only features for the independent and stereo-assisted gates."""

from __future__ import annotations

from base64 import b64decode
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

import numpy as np
from rover_replay import local_motion as L
from rover_replay.records import parse, digest
from visual_motion import evidence as E, profile as P
from wheel_localization import signals as S, model as W, export
from . import observer as O

MODES = ("mono", "dual")
WIDTH = {"mono": 40, "dual": 61}


@lru_cache(maxsize=1)
def local():
    raw = files("rover_replay").joinpath("profiles", "local-motion-1.json").read_bytes()
    if digest(raw) != L.PROFILE:
        raise ValueError("wrong local model")
    spec = parse(raw)
    shape = W.schema("mixed")
    weights = {
        k: np.frombuffer(b64decode(s, validate=True), "<f4").reshape(shape[k])
        for k, s in spec["weights"].items()
    }
    model = W.Model("mixed", weights, spec["reader"])
    if export.package(model) != raw:
        raise ValueError("incompatible command estimate")
    return model


@dataclass(frozen=True)
class Stereo:
    available: np.ndarray
    velocity: np.ndarray
    scale: np.ndarray
    weights: np.ndarray


@dataclass(frozen=True)
class Input:
    features: np.ndarray
    mask: np.ndarray
    choices: np.ndarray
    scale: np.ndarray
    omega: np.ndarray

    @property
    def mode(self):
        return "mono" if self.mask.shape[2] == 2 else "dual"

    def take(self, drives=slice(None), time=slice(None)):
        return Input(*(x[drives, time] for x in vars(self).values()))


def encode(rates, ground, base, stereo=None):
    if rates.mode != "none":
        raise ValueError("unexpected encoders")
    shape = rates.omega.shape
    if ground.shape != (*shape, O.WIDTH):
        raise ValueError("unmatched ground evidence")
    O.validate(ground)
    v, spread = base.velocity, base.spread
    S.finite(v, (*shape, 2), 10.0)
    S.finite(spread, shape, 3.0)
    if not (spread > 0.0).all():
        raise ValueError("invalid motion scale")
    u = rates.u
    drive = u.mean(-1)
    yaw = (u[..., 1] - u[..., 0]) / S.TRACK
    w = rates.omega
    start = np.stack(
        (
            drive,
            yaw,
            w,
            yaw - w,
            v[..., 0],
            v[..., 1] * 10,
            abs(v[..., 0]),
            abs(w),
            10 * spread,
            np.log(30 * spread),
            4 * (drive - v[..., 0]),
            abs(yaw - w),
        ),
        axis=-1,
    )
    g = ground
    x = g[..., 1:3]
    ok = g[..., 0] > 0
    d = x - v
    q = g[..., 13:15] * 10
    delta = x - q
    z = np.stack(
        (
            g[..., 0],
            x[..., 0],
            8 * x[..., 1],
            50 * g[..., 3],
            10 * g[..., 4],
            50 * g[..., 5],
            50 * g[..., 6],
            8 * (g[..., 7] - 1),
            g[..., 8] / 4,
            2 * g[..., 9],
            6 * g[..., 10],
            np.log1p(g[..., 11]) - 3,
            g[..., 12] / 1100.0,
            10 * g[..., 13],
            60 * g[..., 14],
            g[..., 16] / 15,
            g[..., 17] / 6,
            2 * g[..., 18],
            2 * g[..., 19] - 1,
            6 * d[..., 0],
            16 * d[..., 1],
            6 * delta[..., 0],
            16 * delta[..., 1],
            abs(d[..., 0]) / (spread + 0.01),
            abs(d[..., 1]) / (spread + 0.01),
            8 * abs(x[..., 0] - 10 * g[..., 4]),
            20 * abs(x[..., 1] - 10 * g[..., 5]),
            30 * abs(g[..., 3] - g[..., 6]),
        ),
        axis=-1,
    )
    terms = [start, z * ok[..., None]]
    mask = [np.ones(shape, dtype=bool), ok]
    choices = [v, x]
    kind = "mono"
    if stereo is not None:
        kind = "dual"
        y, active = stereo.velocity, stereo.available
        S.finite(y, (*shape, 2), 10.0)
        S.finite(stereo.scale, shape, 3.0)
        S.finite(stereo.weights, (*shape, 5, 2), 1.00001)
        if (
            active.shape != shape
            or active.dtype != np.bool_
            or np.min(stereo.scale) <= 0
            or not np.allclose(stereo.weights.sum(2), 1.0, atol=2e-6, rtol=0)
            or np.min(stereo.weights) < 0
        ):
            raise ValueError("inconsistent stereo input")
        s = y - x
        diff = y - v
        meta = np.stack(
            (
                active.astype("f4"),
                y[..., 0],
                8 * y[..., 1],
                20 * stereo.scale,
                np.log(stereo.scale * 50),
                diff[..., 0] * 6,
                diff[..., 1] * 16,
                s[..., 0] * 10 * ok,
                s[..., 1] * 20 * ok,
                abs(s[..., 0]) * 10 * ok,
                abs(s[..., 1]) * 20 * ok,
            ),
            axis=-1,
        )
        terms.extend(
            [
                meta * active[..., None],
                stereo.weights.reshape(*shape, 10) * active[..., None],
            ]
        )
        mask.append(active)
        choices.append(y)
    features = np.concatenate(terms, axis=-1)
    S.finite(features, (*shape, WIDTH[kind]), 1e6)
    return Input(
        features.clip(-6, 6).astype("f4"),
        np.stack(mask, -1),
        np.stack(choices, -2).astype("f4"),
        spread,
        w,
    )


def prepare(measurements, mode):
    if mode not in MODES:
        raise ValueError("motion sources")
    r = measurements["raw"]
    if r.ndim != 3 or r.shape[-1] != 3:
        raise ValueError("only two requests and a gyro rate")
    rates = S.Evidence("none", r[..., :2], np.empty((*r.shape[:2], 0), "f4"), r[..., 2])
    command = local()(rates)
    stereo = None
    if mode == "dual":
        view = E.View(rates, measurements["images"], measurements["quality"])
        b = E.prepare(view, command)
        prediction = P.load()[0](b)
        stereo = Stereo(
            b.valid[..., 1:].any(-1),
            prediction.velocity,
            prediction.scale,
            prediction.weights,
        )
    return encode(rates, measurements["ground"], command, stereo)
