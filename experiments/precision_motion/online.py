"""Bounded-memory reader. It exposes pose and diagnostics, never motor commands."""

from __future__ import annotations
from collections import deque
from dataclasses import dataclass

import numpy as np

from keyframe_motion import edges as E, online as previous, profile
from . import fusion as F, model as M, observed as O


@dataclass(frozen=True)
class Reading:
    index: int
    pose: np.ndarray
    prior: np.ndarray
    weights: np.ndarray
    residual: np.ndarray
    prediction: np.ndarray
    reason: str


def empty():
    return O.Additional(
        np.zeros(len(O.CONTEXT)),
        np.zeros((2, len(O.LOCAL))),
        np.zeros((2, 2)),
        np.zeros(2, bool),
    )


def loop(history, delta, valid, current, yaw):
    history.append(delta[0].copy() if current and valid[0] else None)
    if valid[1] and len(history) == F.K.LAG and all(v is not None for v in history):
        return F.K.closed(sum(history) - delta[1], yaw, np.bool_(True))
    return np.zeros(4)


class Filter:
    """Consume sealed evidence independently of the batched graph calculation."""

    def __init__(self, model, initial):
        if not isinstance(model, M.Model) or type(initial) is not bool:
            raise ValueError("invalid precision stream")
        self.model = model
        self._last = 0
        self._seen = {0} if initial else set()
        self._offsets = {0: np.zeros(2)}
        self._h = np.zeros(2)
        self._impulse = np.zeros(2)
        self._state = np.zeros(M.HIDDEN)
        self._history = deque(maxlen=F.K.LAG)
        self._fine = deque(maxlen=F.K.LAG)
        self._previous = (
            previous.Filter(profile.load().reader, initial)
            if model.recipe.stacked
            else None
        )
        self._failed = False

    def _check(self, obs, z):
        e = obs.edges
        i = obs.index
        if (
            E.natural(i, 1, E.L.MAX_BLOCKS) != self._last + 1
            or type(obs.delivered) not in (bool, np.bool_)
            or (obs.delivered and i % 2)
            or obs.pose.shape != (3,)
            or obs.body.shape != (E.BODY,)
            or e.anchor.shape != (2,)
            or e.anchor.dtype.kind != "i"
            or e.valid.shape != (2,)
            or e.valid.dtype != bool
            or e.strong.dtype != bool
            or e.strong.shape != (2,)
            or e.delta.shape != (2, 2)
            or e.statistics.shape != (2, E.WIDTH)
            or z.refined.shape != (2,)
            or z.refined.dtype != bool
            or z.fine.shape != (2, 2)
            or z.refinement.shape != (2, len(O.LOCAL))
            or z.plane.shape != (len(O.CONTEXT),)
        ):
            raise ValueError("invalid observation slot")
        arrays = (
            obs.pose,
            obs.body,
            e.statistics,
            e.delta,
            z.fine,
            z.refinement,
            z.plane,
        )
        if not all(np.isfinite(v).all() for v in arrays) or (
            (e.anchor < -1).any()
            or ((e.anchor >= 0).any() and not obs.delivered)
            or (e.valid & (e.anchor < 0)).any()
            or (e.strong & ~e.valid).any()
            or (z.refined & ~e.valid).any()
            or e.delta[~e.valid].any()
            or e.statistics[e.anchor < 0].any()
            or z.fine[~z.refined].any()
            or z.refinement[~z.refined].any()
            or max(abs(e.delta).max(), abs(z.fine).max()) > 2.6
            or (i % 2 and z.plane.any())
        ):
            raise ValueError("unsupported precision evidence")
        a, b = e.anchor
        self._seen = {k for k in self._seen if i - k <= E.MAXIMUM}
        if (a >= 0 and (a not in self._seen or a != max(self._seen))) or (
            b >= 0 and (b != i - E.LONG or b not in self._seen or b >= a)
        ):
            raise ValueError("invalid past time")

    def _signal(self, obs, z, older):
        e = obs.edges
        yaw = np.array(obs.pose[2])
        complete = e.anchor[0] == obs.index - 2
        a = loop(self._history, e.delta, e.valid, complete, yaw)
        b = loop(self._fine, z.fine, z.refined, complete, yaw)
        raw = F.K.features(
            np.concatenate([self._odd, obs.body]),
            np.asarray(obs.delivered),
            e.statistics,
            e.anchor >= 0,
            e.valid,
            e.strong,
            a,
        )
        mass, shift = (
            (older.mass, older.shift)
            if older is not None
            else (np.zeros(3), np.zeros(2))
        )
        features = F.evidence(
            raw, z.plane, z.refinement, z.refined, b, yaw, mass, shift
        )
        offsets = np.concatenate([e.delta, z.fine], axis=0)
        allowed = np.concatenate([e.valid, z.refined])
        return F.Signal(
            features,
            e.anchor,
            offsets,
            allowed,
            e.strong,
            z.refined & F.reliable(z.refinement),
            e.valid[0] & complete,
            yaw,
            mass,
            shift,
        )

    def _gates(self, x):
        recipe = self.model.recipe
        if not recipe.learned:
            return F.conventional(recipe, x)
        w = self.model.weights
        raw = M.normalize(x.vector, w["center"], w["scale"])
        v = np.tanh(M.K.affine(raw, w, "first"))
        if recipe.memory:
            self._state = M.K.recurrent(v, self._state, w)
            v += self._state
        return M.decode_gates(recipe, x, M.K.affine(v, w, "final"))

    def step(self, obs, z):
        if self._failed:
            raise ValueError("aborted precision filter")
        self._failed = True
        self._check(obs, z)
        if not self.model.recipe.fine:
            z = empty()
        i = obs.index
        old = self._previous.advance(obs) if self._previous is not None else None
        pose = obs.pose.copy()
        if i % 2:
            self._odd = obs.body.copy()
            pose[:2] += self._h + 0.5 * self._impulse
            result = Reading(
                i,
                pose,
                obs.pose.copy(),
                np.array([1.0, 0.0, 0.0, 0.0, 0.0]),
                np.zeros(2),
                self._impulse.copy(),
                "between",
            )
        else:
            x = self._signal(obs, z, old)
            gates = self._gates(x)
            w = gates.weights
            if (
                not np.isfinite(w).all()
                or (w < 0).any()
                or w[1:][~x.valid].any()
                or abs(float(w.sum()) - 1.0) > 1.0e-10
                or np.linalg.norm(gates.residual) > F.STACK_LIMIT * (1 - w[0]) + 1.0e-12
                or not np.linalg.norm(gates.prediction)
                <= F.HORIZON * x.recent + 1.0e-12
            ):
                raise ValueError("invalid precision update")
            offset = w[0] * (self._h + self._impulse)
            for k in range(4):
                if w[k + 1]:
                    offset += w[k + 1] * (self._offsets[x.anchor[k % 2]] + x.delta[k])
            self._h = offset + gates.residual
            pose[:2] += self._h
            self._impulse = gates.prediction.copy()
            if obs.delivered:
                self._seen.add(i)
            self._offsets = {k: h for k, h in self._offsets.items() if k in self._seen}
            if obs.delivered:
                self._offsets[i] = self._h.copy()
            reason = (
                "updated"
                if w[1:].any()
                else "ignored"
                if x.valid.any()
                else "unsupported"
                if obs.delivered
                else "missing"
            )
            result = Reading(
                i, pose, obs.pose.copy(), w, gates.residual, gates.prediction, reason
            )
        if not np.isfinite(pose).all():
            raise ValueError("nonfinite estimated pose")
        self._last = i
        self._failed = False
        return result


class Tracker:
    """Accept the launch stereo pair and successive 100 ms command and gyro blocks."""

    def __init__(self, model, up, first, *, fast=True):
        self._base = E.Frontend(up, first)
        self._refine = O.Reader(up, first, fast=fast) if model.recipe.fine else None
        self._filter = Filter(model, first is not None)
        self._failed = False

    def update(self, index, requests, rates, frame):
        if self._failed:
            raise ValueError("aborted precision tracker")
        self._failed = True
        obs = self._base.update(index, requests, rates, frame)
        detail = self._refine.step(obs, frame) if self._refine is not None else empty()
        result = self._filter.step(obs, detail)
        self._failed = False
        return result, obs, detail
