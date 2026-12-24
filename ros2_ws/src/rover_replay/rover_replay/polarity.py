"""Passive direction consistency. Evidence does not identify the failing part."""

from __future__ import annotations
from dataclasses import dataclass

import numpy as np

from .local_motion import DT, RADIUS_M, MAX_BLOCKS, LOCATIONS, _checked

TESTS = ("peer", "command", "either")
SLOW = 0.035
FAST = 0.10
DEMAND = 0.08


@dataclass(frozen=True, slots=True)
class Signals:
    """Independent direction conflict flags ordered by left then right."""

    peer: np.ndarray
    command: np.ndarray
    motion: np.ndarray

    def flags(self, key):
        if key == "peer":
            return self.peer
        if key == "command":
            return self.command
        if key == "either":
            return self.command | self.peer
        raise ValueError("unknown direction test")


class _State:
    def __init__(self, n):
        self.queue = np.zeros((n, 3, 2))
        self.velocity = np.zeros((n, 3, 4, 2))
        self.last_conflict = np.zeros((n, 2), bool)
        self.last_command = None
        rate = DT / np.array([0.05, 0.12, 0.24, 0.36])
        self.alpha = -np.expm1(-rate)[:, None]
        self.decay = self.alpha / rate[:, None]

    def responses(self, u):
        self.queue[:, 1:] = self.queue[:, :-1].copy()
        self.queue[:, 0] = u
        goal = self.queue[:, :, None, :]
        shift = goal - self.velocity
        average = goal - shift * self.decay
        self.velocity += shift * self.alpha
        return average.min((1, 2)), average.max((1, 2))

    def check(self, u, rates):
        lower, upper = self.responses(u)
        groups = rates.reshape(len(u), 2, -1) * RADIUS_M
        # No evidence is represented by a separate motion mask. No encoder
        # value for a missing channel enters a wheel average or comparison.
        low = groups.min(2, initial=0.0)
        high = groups.max(2, initial=0.0)
        strength = np.minimum(-low, high)
        opposed = strength >= SLOW
        peer = (strength >= FAST) | (opposed & self.last_conflict)
        self.last_conflict = opposed
        conflict = ((lower >= DEMAND)[..., None] & (groups <= -DEMAND)) | (
            (upper <= -DEMAND)[..., None] & (groups >= DEMAND)
        )
        command = (
            np.zeros_like(peer)
            if self.last_command is None
            else (conflict & self.last_command).any(2)
        )
        self.last_command = conflict
        return Signals(peer, command, np.maximum(-low, high) >= SLOW)


def compare(layout, u, rates):
    """Causal replay for an aligned batch. Use only completed block means."""
    if (
        type(layout) is not str
        or layout not in LOCATIONS
        or not isinstance(u, np.ndarray)
        or u.ndim != 3
    ):
        raise ValueError("rate_layout")
    n, t, c = u.shape
    if (
        not n
        or not 1 <= t <= MAX_BLOCKS
        or c != 2
        or not isinstance(rates, np.ndarray)
        or rates.shape != (n, t, len(LOCATIONS[layout]))
    ):
        raise ValueError("rate_shape")
    for v, bound in ((u, 1.20001), (rates, 80.0)):
        if v.dtype.kind != "f" or not np.isfinite(v).all() or (abs(v) > bound).any():
            raise ValueError("rate_range")
    state = _State(n)
    blocks = [
        state.check(a.astype(float), v.astype(float))
        for a, v in zip(u.transpose(1, 0, 2), rates.transpose(1, 0, 2), strict=True)
    ]
    return Signals(
        *(
            np.stack([getattr(b, k) for b in blocks], 1)
            for k in ("peer", "command", "motion")
        )
    )


@dataclass(frozen=True, slots=True)
class Alarm:
    layout: str
    index: int
    peer: tuple[bool, bool]
    command: tuple[bool, bool]
    observed: tuple[bool, bool]
    first_peer: int | None
    first_command: int | None


class Monitor:
    """One passive, ordered, calibrated stream. The first conflict stays latched."""

    def __init__(self, layout):
        if type(layout) is not str or layout not in LOCATIONS:
            raise ValueError("rate_layout")
        self._layout = layout
        self._state = _State(1)
        self._next = 0
        self._peer = None
        self._command = None
        self._failed = False

    def observe(self, index, request, rates):
        if self._failed:
            raise ValueError("direction_history_lost")
        self._failed = True
        if type(index) is not int or index != self._next or index >= MAX_BLOCKS:
            raise ValueError("direction_order")
        _checked(request, 2, 1.20001)
        _checked(rates, len(LOCATIONS[self._layout]), 80.0)
        z = self._state.check(np.array([request], float), np.array([rates], float))
        if self._peer is None and z.peer.any():
            self._peer = index
        if self._command is None and z.command.any():
            self._command = index
        self._next += 1
        self._failed = False
        return Alarm(
            self._layout,
            index,
            tuple(z.peer[0].tolist()),
            tuple(z.command[0].tolist()),
            tuple(z.motion[0].tolist()),
            self._peer,
            self._command,
        )
