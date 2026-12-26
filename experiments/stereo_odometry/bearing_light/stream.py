"""Causal rotation readout with fixed opportunities and a bounded retry history."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..distant import angles, observations
from . import matching

METHODS = ("native", "gain", "warp", "plane", "bridge")


@dataclass
class Anchor:
    index: int
    pair: object
    pose: np.ndarray = field(default_factory=lambda: np.eye(4))

    def advance(self, index, delta):
        self.pose = self.pose @ delta
        return index - self.index <= observations.LIMIT and np.trace(
            self.pose[:3, :3]
        ) > 1.0 + 2.0 * np.cos(observations.MAX_TURN)


@dataclass(frozen=True)
class Result:
    update: angles.Update
    attempts: tuple

    def summary(self):
        omega = self.update.omega
        return dict(
            reason=self.update.reason,
            attempts=list(self.attempts),
            omega=None if omega is None else omega.tolist(),
        )


def measure(ends, pair, mode, cache):
    history = []
    for frame in ends:
        if frame.index not in cache:
            cache[frame.index] = (matching.forecast(frame.pair, frame.pose), {})
        cue, trials = cache[frame.index]
        if mode not in trials:
            tracks, counts = matching.measure(frame.pair, pair, cue, mode)
            update = angles.solve(tracks, frame.pose, "joint")
            trials[mode] = (
                update,
                dict(start=frame.index, reason=update.reason, **counts),
            )
        update, record = trials[mode]
        history.append(record)
        if update.omega is not None:
            break
    return Result(update, tuple(history))


class Window:
    """At most three anchor pairs. A successful estimate always clears the history."""

    def __init__(self, methods):
        if (
            not methods
            or len(set(methods)) != len(methods)
            or not set(methods).issubset(METHODS)
        ):
            raise ValueError("unknown angular methods")
        self.methods = tuple(methods)
        self.last = None
        self.index = -1
        self.failed = False
        self.reset(None)

    def reset(self, pair):
        self.anchor = None if pair is None else Anchor(self.index, pair)
        self.older = []

    def step(self, stamp, pair, delta):
        if self.failed:
            raise ValueError("aborted bearing stream")
        self.failed = True
        if type(stamp) is not int or (self.last is not None and stamp <= self.last):
            raise ValueError("nonmonotonic camera clock")
        if delta is not None and (
            self.anchor is None
            or pair is None
            or self.last is None
            or stamp - self.last > observations.GAP
            or not observations.valid_transform(delta)
        ):
            raise ValueError("invalid visual increment")
        self.index += 1
        self.last = stamp
        result = {}
        if delta is None or not self.anchor.advance(self.index, delta):
            self.reset(pair)
        else:
            self.older = [x for x in self.older if x.advance(self.index, delta)]
            if np.linalg.norm(self.anchor.pose[:3, 3]) >= observations.SPACING:
                cache = {}
                for name in self.methods:
                    if name == "bridge":
                        result[name] = measure(
                            [*self.older, self.anchor], pair, "plane", cache
                        )
                    else:
                        result[name] = measure([self.anchor], pair, name, cache)
                if "bridge" in result and result["bridge"].update.omega is None:
                    self.older = [*self.older, self.anchor][-2:]
                else:
                    self.older = []
                self.anchor = Anchor(self.index, pair)
        self.failed = False
        return result


class Reader:
    """Use a single selected variant from conditioned stereo and the raw visual step."""

    def __init__(self, name):
        self.name = name
        self.window = Window((name,))
        self.aborted = False

    def step(self, stamp, pair, delta):
        if self.aborted:
            raise ValueError("aborted angular update")
        self.aborted = True
        report = self.window.step(stamp, pair, delta).get(self.name)
        value = angles.corrected(delta, None if report is None else report.update, 1.0)
        self.aborted = False
        return value, report
