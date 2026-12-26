"""Bounded, passive 100 ms estimates with a 200 ms stereo clock."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np

from ground_motion import plane
from keyframe_motion import edges
from visual_motion import imu, profile
from visual_motion.reacquire import alignment
from .. import direct, observed, online, radius
from . import optics

MAX_CLOSURE_M = 0.10


class Closure:
    """Check a one-second edge against the measured five-step path during clipping."""

    def __init__(self):
        self._chain = deque(maxlen=edges.LONG // edges.STRIDE)

    def check(self, obs, z, evidence):
        if obs.index % edges.STRIDE:
            return None
        e = obs.edges
        short = e.valid[0] and e.anchor[0] == obs.index - edges.STRIDE
        step = z.fine[0] if z.refined[0] else e.delta[0]
        self._chain.append((step.copy() if short else None, evidence.clipped))
        if (
            not e.valid[1]
            or len(self._chain) < self._chain.maxlen
            or any(step is None for step, _ in self._chain)
            or max(clip for _, clip in self._chain) <= 0.15
        ):
            return None
        # Deltas are offsets from the same gyro/command trajectory, in
        # launch axes. Its increments cancel when the loop is closed.
        path = sum(step for step, _ in self._chain)
        gap = np.linalg.norm(e.delta[1] - path)
        if z.refined[1]:
            gap = min(gap, np.linalg.norm(z.fine[1] - path))
        return float(gap)


def omit_long(obs, z):
    """Withdraw both long proposals while retaining the real anchor and its diagnostics."""
    e = obs.edges
    clean = replace(
        e, valid=e.valid.copy(), strong=e.strong.copy(), delta=e.delta.copy()
    )
    clean.valid[1] = clean.strong[1] = False
    clean.delta[1] = 0
    extra = replace(
        z, refinement=z.refinement.copy(), fine=z.fine.copy(), refined=z.refined.copy()
    )
    extra.refined[1] = False
    extra.fine[1] = 0
    extra.refinement[1] = 0
    return replace(obs, edges=clean), extra


@dataclass(frozen=True)
class _Anchor:
    frame: observed.Frame
    conditioned: bool

    @cached_property
    def normalized(self):
        # During a transition use matching representations on *both* sides
        # of the direct residual, including a previously nominal anchor.
        if self.conditioned:
            return self.frame
        obs = self.frame.observation
        pixels = np.stack([optics.local(a, weighted=True) for a in obs.pixels])
        return observed.Frame(replace(obs, pixels=pixels), direct.images(pixels))


@dataclass(frozen=True)
class Reading:
    index: int
    pose: np.ndarray
    evidence: optics.Evidence
    reason: str
    updated: bool
    scale_m: float
    radius_m: float
    closure_m: float | None


class Tracker:
    """Adapt only visual evidence. The released motion and scale nets are frozen."""

    def __init__(self, release, up, first, *, multiplier=1.0, fast=True):
        if (
            type(multiplier) is not float
            or not np.isfinite(multiplier)
            or not 0 < multiplier <= 1e5
            or type(fast) is not bool
        ):
            raise ValueError("invalid exposure configuration")
        frame, self.initial = optics.prepare(0, first)
        self._base = edges.Frontend(up, optics.search(frame, self.initial))
        self._closure = Closure()
        self._anchors = {}
        self._surface = observed.Surface(fast)
        self._filter = online.Filter(release.reader, frame is not None)
        self._meter = radius.Stream(release.diagnostic, release.recurrent)
        self._factor = multiplier
        self._fast = fast
        self._failed = False
        start = observed.make_frame(0, np.zeros(3), imu.level(up), frame)
        if start is not None:
            self._anchors[0] = _Anchor(start, self.initial.suspect)
            self._surface.update(0, start.observation)

    def _refine(self, obs, pair, evidence):
        z = online.empty()
        i = obs.index
        if i % 2:
            return z
        self._anchors = {
            j: f for j, f in self._anchors.items() if i - j <= edges.MAXIMUM
        }
        rotation = edges.turn(obs.pose[2]) @ imu.level(obs.body[6:9])
        frame = observed.make_frame(i, obs.pose, rotation, pair)
        z.plane[:] = self._surface.update(i, frame.observation if frame else None)
        if frame is None:
            return z

        current = _Anchor(frame, evidence.suspect)
        change = z.plane[:3] if z.plane[6] else np.zeros(3)
        recenter = bool(np.any(abs(change) > [0.016, 0.016, 0.022]))
        mount = alignment.adjusted(profile.load()[1], change)
        for k, j in enumerate(obs.edges.anchor):
            if not obs.edges.valid[k]:
                continue
            before = self._anchors[j]
            normalize = before.conditioned or current.conditioned
            try:
                delta, info = observed.match(
                    before.normalized if normalize else before.frame,
                    current.normalized if normalize else current.frame,
                    obs.edges.delta[k],
                    mount,
                    recenter,
                    self._fast,
                )
            except (plane.Lost, np.linalg.LinAlgError):
                continue
            z.refinement[k] = info
            z.fine[k] = delta
            z.refined[k] = True
        self._anchors[i] = current
        return z

    def update(self, index, requests, rates, pair):
        if self._failed:
            raise ValueError("aborted exposure tracker")
        self._failed = True
        frame, evidence = optics.prepare(index, pair)
        obs = self._base.update(index, requests, rates, optics.search(frame, evidence))
        z = self._refine(obs, frame, evidence)
        closure = self._closure.check(obs, z, evidence)
        if closure is not None and closure > MAX_CLOSURE_M:
            obs, z = omit_long(obs, z)
        out = self._filter.step(obs, z)
        base = self._meter.update(out, obs, z)
        reason = "unusable" if evidence.state == optics.State.UNUSABLE else out.reason
        reading = Reading(
            index,
            out.pose,
            evidence,
            reason,
            reason == "updated",
            base,
            base * self._factor,
            closure,
        )
        self._failed = False
        return reading
