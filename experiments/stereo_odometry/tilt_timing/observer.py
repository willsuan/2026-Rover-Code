"""Causal tilt compensation applied to future translations only."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, replace
from math import atan2, cos, radians

import numpy as np

from .. import attitude
from ..sky import estimator, methods, sun

FRESH_US = 5_000_000
IDENTITY = np.eye(3)
RIGHT = np.array([1.0, 0.0, 0.0])


@dataclass(frozen=True)
class Options:
    lag_ms: int = 0
    pitch_rad: float = 0.0
    horizon_s: int = 0

    def __post_init__(self):
        if (
            type(self.lag_ms) is not int
            or not -750 <= self.lag_ms <= 1250
            or type(self.pitch_rad) not in (float, int)
            or not abs(self.pitch_rad) <= radians(2)
            or type(self.horizon_s) is not int
            or self.horizon_s not in (0, 10, 30, 60)
        ):
            raise ValueError("unsupported tilt options")


def robust_mean(values):
    """Four passes of bounded angular-residual weighting on the unit sphere."""
    u = np.asarray(values, float)
    if u.ndim != 2 or u.shape[1] != 3 or not len(u):
        raise ValueError("no gravity support")
    center = attitude.unit(np.median(u, axis=0))
    for _ in range(4):
        residual = np.sum((u - center) ** 2, axis=1)
        weight = 1.0 / (1 + residual / radians(4) ** 2)
        center = attitude.unit(weight @ u)
    return center, float(weight.sum())


def minimal(source, target):
    a, b = attitude.unit(source), attitude.unit(target)
    cross = np.cross(a, b)
    amount = float(np.linalg.norm(cross))
    dot = float(a @ b)
    if amount < 1e-12:
        if dot < 0:
            raise ValueError("ambiguous gravity rotation")
        return np.zeros(3)
    return cross * (atan2(amount, dot) / amount)


class Visual:
    """A time-limited ring of camera rotations relative to an arbitrary visual axis."""

    def __init__(self, stamp):
        self.buffer = deque([(stamp, IDENTITY)])

    def advance(self, stamp, rotation):
        t, r = self.buffer[-1]
        if type(stamp) is not int or not 0 < stamp - t <= 3_000_000:
            raise ValueError("invalid vision clock")
        self.buffer.append((stamp, r @ rotation))
        while len(self.buffer) > 2 and self.buffer[1][0] <= t - 1_250_000:
            self.buffer.popleft()

    def at(self, stamp):
        end, latest = self.buffer[-1]
        if not self.buffer[0][0] <= stamp <= end:
            raise ValueError("outside visual history")
        if stamp == end:
            return latest
        for time, axes in reversed(self.buffer):
            if time == stamp:
                return axes
            if time < stamp:
                vector = attitude.log(axes.T @ latest)
                return axes @ attitude.exp(vector * ((stamp - time) / (end - time)))
            end, latest = time, axes
        raise ValueError("unavailable visual timestamp")


class Reader:
    """Wrap the unchanged Steady filter. Latch failed input instead of advancing."""

    def __init__(self, stamp, initial, options):
        if not isinstance(options, Options):
            raise ValueError("invalid tilt configuration")
        self.start = stamp
        self.options = options
        self.visual = Visual(stamp)
        self.reference = estimator.Filter(
            stamp, initial, sun.DEVON, methods.CANDIDATES["steady"]
        )
        self.seen = dict(tilt=-1, sun=-1)
        self.pitch = attitude.exp(RIGHT * options.pitch_rad)
        self.previous = IDENTITY
        self.pending = deque()
        self.samples = deque()
        self.extra = Counter()
        self.aborted = False

    def retime(self, stamp, packet):
        adjusted = []
        last = -1
        prior = self.reference.previous
        for event in packet:
            if (
                not isinstance(event, attitude.Reading)
                or event.time_us <= self.seen[event.source]
                or not last <= event.time_us <= stamp
            ):
                raise ValueError("invalid tilt packet order")
            last = self.seen[event.source] = event.time_us
            if event.source == "sun" or self.options.lag_ms == 0:
                adjusted.append(event)
                continue
            if event.time_us <= prior:
                self.extra["stale_input"] += 1
                continue
            physical = event.time_us - self.options.lag_ms * 1000
            if physical < self.start:
                self.extra["before_history"] += 1
                continue
            if physical > event.time_us:
                self.pending.append(replace(event, time_us=physical))
                if physical > stamp:
                    self.extra["queued"] += 1
                continue
            at_stamp = self.visual.at(event.time_us)
            earlier = self.visual.at(physical)
            transported = attitude.unit(at_stamp.T @ earlier @ event.camera_vector)
            adjusted.append(
                replace(event, camera_vector=tuple(map(float, transported)))
            )
            self.extra["transported"] += 1
        while self.pending and self.pending[0].time_us <= stamp:
            adjusted.append(self.pending.popleft())
            self.extra["retimed"] += 1
        return sorted(adjusted, key=lambda e: e.time_us)

    def append(self, events):
        if not self.options.horizon_s:
            return
        observer = self.reference
        common = observer.rotation @ self.visual.at(observer.previous).T
        for item in events:
            if item.source != "tilt" or item.time_us <= observer.previous:
                continue
            direction = self.visual.at(item.time_us) @ item.camera_vector
            if float(estimator.DOWN @ common @ direction) < cos(radians(20)):
                self.extra["history_outlier"] += 1
                continue
            self.samples.append((item.time_us, direction))
            self.extra["voters"] += 1

    def adjustment(self, stamp):
        while (
            self.samples
            and self.samples[0][0] < stamp - 1_000_000 * self.options.horizon_s
        ):
            self.samples.popleft()
        last = self.reference.age["tilt"]
        if last is None or stamp - last > FRESH_US:
            return IDENTITY
        active = self.options.pitch_rad != 0
        if active:
            self.extra["constant_steps"] += 1
        fixed = self.pitch if active else IDENTITY
        if len(self.samples) < 3:
            return fixed
        mean, effective = robust_mean([v for _, v in self.samples])
        camera = self.visual.at(stamp).T @ mean
        desired = self.reference.rotation.T @ estimator.DOWN
        angle = minimal(camera, desired) * (effective / (effective + 12.0))
        if np.linalg.norm(angle) > radians(3):
            self.extra["limited_steps"] += 1
        self.extra["history_steps"] += 1
        return attitude.exp(estimator.clip_norm(angle, radians(3))) @ fixed

    def step(self, stamp, increment, packet):
        if self.aborted:
            raise ValueError("aborted tilt observer")
        self.aborted = True
        if (
            not isinstance(increment, np.ndarray)
            or increment.shape != (4, 4)
            or not np.isfinite(increment).all()
        ):
            raise ValueError("invalid camera motion")
        self.visual.advance(stamp, increment[:3, :3])
        events = self.retime(stamp, packet)
        self.append(events)
        delta = self.reference.step(stamp, increment, events)
        offset = self.adjustment(stamp)
        if self.previous is not IDENTITY or offset is not IDENTITY:
            delta[:3, :3] = self.previous.T @ delta[:3, :3] @ offset
        self.previous = offset
        self.aborted = False
        return delta

    def diagnostics(self):
        return dict(
            counts=dict(self.reference.counts),
            ages_us=self.reference.ages(),
            extra=dict(self.extra),
            pending=len(self.pending),
        )
