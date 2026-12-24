"""Streaming sensor replay. Bounded image history, no simulator or training imports."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np
from rover_replay import local_motion
from rover_replay.geometry import Pose
from rover_replay.records import natural
from stereo_quality.data import Images
from visual_motion import imu, online as previous, optical, profile, fusion
from wheel_localization import signals as S, model as W
from . import observer as O, inputs as I, model as M


@dataclass(frozen=True)
class Update:
    pose: Pose
    velocity: tuple[float, float]
    heading_radps: float
    estimated_error_mps: float
    available: tuple[bool, ...]
    weights: tuple[tuple[float, float], ...]
    ground_reason: str
    stereo_reasons: tuple[str, ...]
    ground: np.ndarray
    local: tuple[float, float]


def batch(z):
    return np.asarray(z, dtype=np.float32)[None, None]


class Gate:
    def __init__(self, model: M.Model):
        self.model = model
        self.memory = tuple(deque(maxlen=k) for k in M.DELAYS)

    def step(self, x):
        if x.mode != self.model.mode or x.omega.shape != (1, 1):
            raise ValueError("stream shape")
        w = self.model.weights
        h = W.unit(w["embed.weight"] @ x.features[0, 0] + w["embed.bias"])
        for j, past in enumerate(self.memory):
            z = w[f"local.{j}.weight"] @ h + w[f"local.{j}.bias"]
            if len(past) == past.maxlen:
                z += w[f"past.{j}.weight"] @ past[0]
            past.append(h)
            h = h + M.residual(z)
        return M.decode(x, (w["read.weight"] @ h + w["read.bias"])[None, None])


class Stream:
    """The caller owns receipt validation, clocks and an independently checked mount.

    Only the specified nominal crop and optics are supported. The optional
    geometry factory must implement the same registration contract.
    """

    def __init__(self, model, up, left, right=None, *, geometry=None):
        if not isinstance(model, M.Model):
            raise ValueError("absent ground model")
        camera, self.mount = profile.load()
        self.stereo = model.mode == "dual"
        self.attitude = imu.Attitude(up)
        self.ground = O.Observer(self.mount, left)
        if geometry is not None:
            self.ground.geometry = geometry(self.mount)
        if self.stereo:
            self.matcher = optical.Observer(self.mount)
            self.matcher.start(self._pair(left, right))
            self.previous = previous.Reader("none", fusion.PRIMARY, camera)
        elif right is not None:
            raise ValueError("unexpected second image")
        self.local = local_motion.Reader("none")
        self.gate = Gate(model)
        self.pose = Pose(0.0, 0.0, 0.0)
        self.failed = False
        self.index = 0

    def _pair(self, left, right):
        if right is None:
            return None
        if left is None:
            raise ValueError("unpaired right image")
        return Images(self.mount.calibration, left, right)

    def update(self, index, commands, gyro, left, right=None):
        if self.failed:
            raise ValueError("aborted drive")
        self.failed = True
        if natural(index, 1, local_motion.MAX_BLOCKS) != self.index + 1 or (
            not self.stereo and right is not None
        ):
            raise ValueError("unknown camera layout or missed interval")
        S.finite(commands, (5, 2), 1.20001)
        delta = self.attitude.advance(gyro)
        u = commands.mean(0).astype("f4")
        request = tuple(u.tolist())
        turn = float(np.float32(delta.angle / S.DT))
        step = self.local.feed(request, (), turn)
        prior = W.Estimate(batch((step.forward, step.lateral)), batch(step.spread))
        rates = S.Evidence("none", batch(u), batch(()), batch(turn))
        features, reason = self.ground.update(index, left, delta)
        pair = None
        refusals = ()
        if self.stereo:
            view = self.matcher.observe(index, self._pair(left, right), delta)
            refusals = view.refusals
            estimate = self.previous.feed(
                index, request, (), turn, view.solutions, view.quality
            )
            pair = I.Stereo(
                np.array([[not estimate.missing]]),
                batch(estimate.velocity),
                batch(estimate.scale),
                batch(estimate.weights),
            )
        data = I.encode(rates, batch(features), prior, pair)
        pred = self.gate.step(data)
        x, y = map(float, pred.velocity[0, 0])
        p = self.pose
        mid = p.yaw + turn * S.DT * 0.5
        c, s = math.cos(mid), math.sin(mid)
        self.pose = Pose(
            p.x + (c * x - s * y) * S.DT,
            p.y + (s * x + c * y) * S.DT,
            p.yaw + turn * S.DT,
        )
        self.index = index
        self.failed = False
        return Update(
            self.pose,
            (x, y),
            turn,
            float(pred.scale[0, 0]),
            tuple(data.mask[0, 0, 1:].tolist()),
            tuple(map(tuple, pred.weights[0, 0].tolist())),
            reason,
            refusals,
            features,
            tuple(prior.velocity[0, 0].tolist()),
        )
