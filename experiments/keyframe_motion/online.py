"""Bounded streaming implementation, independent of the batched graph solver."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import numpy as np

from . import edges as E, design as D, model as M


@dataclass(frozen=True)
class Reading:
    index: int
    pose: np.ndarray
    prior: np.ndarray
    anchor: np.ndarray
    valid: np.ndarray
    strong: np.ndarray
    mass: np.ndarray
    shift: np.ndarray
    delivered: bool
    reason: str


class Filter:
    """Advance one sealed frontend update at a time, including intervening slots."""

    def __init__(self, model, initial):
        if type(model) is not M.Model or type(initial) is not bool:
            raise ValueError("missing tracking configuration")
        self.model = model
        self._seen = {0} if initial else set()
        self._h = {0: np.zeros(2)}
        self._history = deque(maxlen=D.LAG)
        self._state = np.zeros(M.HIDDEN)
        self._step = 0
        self._failed = False

    def _net(self, obs, mask, valid, delta, anchor):
        p = self.model.recipe
        w = self.model.weights
        complete = bool(valid[0] and anchor[0] == obs.index - 2)
        self._history.append(delta[0].copy() if complete else None)
        yaw = obs.pose[2]
        loop = np.zeros(4)
        if (
            valid[1]
            and p.memory
            and len(self._history) == D.LAG
            and all(a is not None for a in self._history)
        ):
            error = sum(self._history) - delta[1]
            loop = D.closed(error, yaw, np.bool_(True))
        x = D.features(
            np.concatenate((self._odd, obs.body)),
            np.asarray(obs.delivered),
            obs.edges.statistics,
            mask,
            valid,
            mask & obs.edges.strong,
            loop,
        )
        v = D.normalize(x, mask, w["center"], w["scale"])
        encoded = np.tanh(M.affine(v, w, "first"))
        if p.memory:
            self._state = M.recurrent(encoded, self._state, w)
            encoded += self._state
        return M.decode_scores(M.affine(encoded, w, "final"), valid, yaw)

    def advance(self, obs):
        if self._failed:
            raise ValueError("aborted keyframe stream")
        self._failed = True
        i = obs.index
        e = obs.edges
        if (
            E.natural(i, 1, E.L.MAX_BLOCKS) != self._step + 1
            or type(obs.delivered) not in (bool, np.bool_)
            or obs.pose.shape != (3,)
            or obs.pose.dtype != np.float64
            or e.anchor.shape != (2,)
            or e.anchor.dtype.kind != "i"
            or e.valid.shape != (2,)
            or e.valid.dtype != np.bool_
            or e.strong.shape != (2,)
            or e.strong.dtype != np.bool_
            or e.delta.shape != (2, 2)
            or e.statistics.shape != (2, E.WIDTH)
            or not np.isfinite(e.statistics).all()
            or np.any(e.delta[~e.valid])
            or np.any(e.statistics[e.anchor < 0])
            or obs.body.shape != (E.BODY,)
            or not np.isfinite(obs.pose).all()
            or not np.isfinite(obs.body).all()
            or (obs.delivered and i % 2)
            or np.any(e.strong & ~e.valid)
            or np.any(e.valid & (e.anchor < 0))
            or np.any(e.anchor < -1)
            or (e.anchor[0] >= 0 and e.anchor[0] != max(self._seen, default=-1))
            or (np.any(e.anchor >= 0) and not obs.delivered)
            or any(
                a >= 0 and (a not in self._seen or i - a > E.MAXIMUM) for a in e.anchor
            )
            or (
                e.anchor[1] >= 0
                and (e.anchor[1] != i - E.LONG or e.anchor[0] <= e.anchor[1])
            )
            or not np.isfinite(e.delta).all()
            or np.max(abs(e.delta)) > 2.6
        ):
            raise ValueError("invalid keyframe order or evidence")
        p = self.model.recipe
        previous = self._h[i - 1 if i % 2 else i - 2]
        anchor = e.anchor.copy()
        if p.mode == "short" or (p.mode == "sparse" and i % E.LONG):
            anchor[1] = -1
        if p.kind == "prior":
            anchor[:] = -1
        mask = anchor >= 0
        valid = mask & e.valid
        strong = mask & e.strong
        if i % 2:
            self._odd = obs.body.copy()
            offset = previous
            mass = np.array([1.0, 0.0, 0.0])
            shift = np.zeros(2)
            reason = "between"
        else:
            delta = np.where(valid[:, None], e.delta, 0.0)
            if p.kind in D.LEARNED:
                mass, shift = self._net(obs, mask, valid, delta, anchor)
            else:
                mass, shift = D.gains(p, strong), np.zeros(2)
            if (
                np.any(mass < 0)
                or abs(mass.sum() - 1) > 1.0e-12
                or np.any(mass[1:][~valid])
                or np.linalg.norm(shift) > D.LIMIT * mass[1:].sum() + 1.0e-12
            ):
                raise ValueError("unbounded keyframe correction")
            offset = mass[0] * previous
            for weight, start, change in zip(mass[1:], anchor, delta, strict=True):
                if weight:
                    offset += weight * (self._h[start] + change)
            offset += shift
            if not obs.delivered:
                reason = "missing"
            elif not mask.any():
                reason = "no_anchor"
            elif not valid.any():
                reason = "weak"
            elif not mass[1:].any():
                reason = "declined"
            else:
                reason = "updated"
            self._h[i] = offset
            self._h = {k: v for k, v in self._h.items() if i - k < E.MAXIMUM}
            if obs.delivered:
                self._seen.add(i)
            self._seen = {k for k in self._seen if i - k < E.MAXIMUM}
        pose = obs.pose.copy()
        pose[:2] += offset
        if not np.isfinite(pose).all():
            raise ValueError("nonfinite keyframe position")
        self._step = i
        self._failed = False
        return Reading(
            i,
            pose,
            obs.pose.copy(),
            anchor,
            valid,
            strong,
            mass,
            shift,
            obs.delivered,
            reason,
        )


class Tracker:
    """One drive, optional image pair at launch, then on even slots only."""

    def __init__(self, up, first, model):
        self._filter = Filter(model, first is not None)
        self._front = E.Frontend(up, first, mode=model.recipe.mode)
        self._failed = False

    def update(self, index, commands, rates, frame):
        if self._failed:
            raise ValueError("aborted camera drive")
        self._failed = True
        obs = self._front.update(index, commands, rates, frame)
        reading = self._filter.advance(obs)
        self._failed = False
        return reading
