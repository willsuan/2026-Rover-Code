"""Passive, bounded streaming checks on a 7.2 second synthetic reference.

The classifier uses independent pose observations. It can flag lack of
progress, never authorize motion or certify a route free of contacts.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
import math
import numpy as np

from .records import identifier, natural, finite, canonical, digest, parse
from .clock import Stamp

PROFILE = "d35aae0243d1450ee048dbae57744da9ffd31a335bb9a6b1d70909a0fbd3ded6"
STEPS = 36
PERIOD_MS = 200
AGE_MS = 100
Pose = tuple[float, float, float]
Control = tuple[float, float]


def coordinates(v, n, bound):
    if (
        type(v) is not tuple
        or len(v) != n
        or not finite(*v)
        or max(map(abs, v)) > bound
    ):
        raise ValueError("progress_values")
    return v


@dataclass(frozen=True, slots=True)
class Reference:
    run: str
    generation: int
    epoch: int
    start_ms: int
    frame: str
    source: str
    scheduled: tuple[Pose, ...]
    goal: Pose

    def __post_init__(self):
        for s in (self.run, self.frame, self.source):
            identifier(s)
        natural(self.generation, 1)
        natural(self.epoch, 1)
        natural(self.start_ms)
        natural(self.start_ms + STEPS * PERIOD_MS)
        if type(self.scheduled) is not tuple or len(self.scheduled) != STEPS:
            raise ValueError("reference_length")
        for p in (*self.scheduled, self.goal):
            coordinates(p, 3, 49.99)

    @property
    def identity(self):
        return digest(
            canonical(
                [
                    self.run,
                    self.generation,
                    self.epoch,
                    self.start_ms,
                    self.frame,
                    self.source,
                    self.scheduled,
                    self.goal,
                ]
            )
        )


@dataclass(frozen=True, slots=True)
class Sample:
    """Two 100 ms commands preceding the tagged opportunity, oldest first."""

    reference: str
    source: str
    sequence: int
    taken: Stamp
    received_ms: int
    healthy: bool
    independent: bool
    measured: Pose
    previous: tuple[Control, Control]


@dataclass(frozen=True, slots=True)
class Observation:
    reference: str
    count: int
    score: float | None
    warning_ms: int | None
    fault: str
    checked_ms: int
    expires_ms: int

    def usable(self, reference, now_ms):
        return (
            type(reference) is str
            and self.reference == reference
            and not self.fault
            and self.score is not None
            and self.checked_ms <= natural(now_ms) < self.expires_ms
        )


@lru_cache(maxsize=1)
def parameters():
    blob = files(__package__).joinpath("profiles", "progress-1.json").read_bytes()
    if digest(blob) != PROFILE:
        raise ValueError("progress_weights")
    obj = parse(blob)
    x = []
    for k in ("mean", "scale", "coefficients"):
        a = np.frombuffer(
            np.asarray(obj[k], dtype=np.float32).tobytes(), dtype=np.float32
        )
        if (
            a.shape != (26,)
            or not np.isfinite(a).all()
            or (k == "scale" and a.min() < 1e-5)
        ):
            raise ValueError("progress_weights")
        x.append(a)
    return (*x, np.float32(obj["bias"]), obj["threshold"])


def angle(x):
    return math.atan2(math.sin(x), math.cos(x))


def project(first, second, heading):
    x, y = first[0] - second[0], first[1] - second[1]
    c, s = math.cos(heading), math.sin(heading)
    return x * c + y * s, -x * s + y * c


class Linear:
    """One previous pose and six previous increments suffice for the score."""

    def __init__(self):
        self.mean, self.scale, self.weight, self.bias, self.threshold = parameters()
        self.last = None
        self.trail = []
        self.step = 0

    def observe(self, pose, target, previous, goal):
        if self.step >= STEPS:
            raise ValueError("schedule_ended")
        dt = PERIOD_MS / 1000.0
        elapsed = self.step * dt
        dist = math.dist(pose[:2], goal[:2])
        err = math.dist(target[:2], pose[:2])
        along, cross = project(target, pose, target[2])
        prior, old, remaining = self.last or (pose, target, dist)
        dx, dy = project(pose, prior, prior[2])
        yaw = angle(pose[2] - prior[2]) / dt
        speed = dx / dt
        drift = (remaining - dist) / dt
        desired = math.dist(target[:2], old[:2]) / dt
        left, right = ((a + b) * 0.5 for a, b in zip(*previous))
        high = max(abs(x) for pair in previous for x in pair)
        demand, turn = (left + right) * 0.5, right - left
        slip = demand - speed
        trail = self.trail + [(err, drift, float(high >= 0.94), slip, speed, demand)]

        def lag(n):
            return err - trail[max(0, len(trail) - n - 1)][0]

        def avg(col, n=3):
            return sum(v[col] for v in trail[-n:]) / min(len(trail), n)

        row = np.asarray(
            [
                elapsed,
                dist,
                err,
                along,
                abs(cross),
                abs(angle(target[2] - pose[2])),
                dist / (7.45 - elapsed),
                high,
                demand,
                abs(turn),
                speed,
                abs(dy / dt),
                abs(yaw),
                desired,
                drift,
                slip,
                abs(turn * 0.5 - yaw),
                turn * yaw,
                lag(3),
                avg(1),
                avg(2),
                avg(3),
                avg(4),
                avg(5),
                lag(6),
                avg(3, 6),
            ],
            dtype=np.float32,
        )
        value = float(
            np.dot(((row - self.mean) / self.scale).clip(-8.0, 8.0), self.weight)
            + self.bias
        )
        if not math.isfinite(value):
            raise ValueError("progress_score")
        self.step += 1
        self.trail = trail[-6:]
        self.last = (pose, target, dist)
        return value


class Monitor:
    """Single reader, fixed trip. Latch the first warning and any loss of evidence."""

    def __init__(self, reference: Reference):
        if type(reference) is not Reference:
            raise ValueError("reference")
        self.plan = reference
        self.identity = reference.identity
        self._last_time = reference.start_ms
        self._expires = reference.start_ms
        self._detector = Linear()
        self._score = None
        self._alarm = None
        self._fault = ""
        self._same = 0
        self._on_reference = 0

    def _validate(self, x, now):
        n = self._detector.step
        if (
            type(x) is not Sample
            or type(x.reference) is not str
            or type(x.source) is not str
            or x.reference != self.identity
            or x.source != self.plan.source
            or type(x.taken) is not Stamp
            or x.taken.epoch != self.plan.epoch
        ):
            raise ValueError("pose_binding")
        if (
            n >= STEPS
            or natural(x.sequence) != n
            or x.taken.ms != self.plan.start_ms + n * PERIOD_MS
        ):
            raise ValueError("pose_order")
        if (
            not x.taken.ms + x.taken.error_ms
            <= natural(x.received_ms)
            <= now
            < x.taken.expires(AGE_MS)
            or now < self._last_time
        ):
            raise ValueError("pose_clock")
        if x.healthy is not True or x.independent is not True:
            raise ValueError("pose_source")
        coordinates(x.measured, 3, 49.99)
        if type(x.previous) is not tuple or len(x.previous) != 2:
            raise ValueError("progress_demand")
        for v in x.previous:
            coordinates(v, 2, 0.950001)
        busy = max(abs(z) for v in x.previous for z in v)
        if n == 0 and busy:
            raise ValueError("progress_initial_demand")
        # Exact copies can occur under quantization or at rest. Withhold
        # an assessment rather than diagnosing a hardware or motion fault.
        duplicate = n > 0 and x.measured == self._detector.last[0]
        self._same = self._same + 1 if duplicate and busy > 0.1 else 0
        target = self.plan.scheduled[n]
        self._on_reference = self._on_reference + 1 if x.measured == target else 0
        if self._same >= 2 or self._on_reference >= 3:
            raise ValueError("pose_repeated")
        return target

    def _result(self):
        return Observation(
            self.identity,
            self._detector.step,
            None if self._fault else self._score,
            self._alarm,
            self._fault,
            self._last_time,
            self._expires,
        )

    def check(self, now_ms):
        """A missing receipt becomes a fault at its latest usable instant."""
        if not self._fault:
            now = natural(now_ms)
            n = self._detector.step
            if now < self._last_time:
                self._fault = "clock_reversed"
            elif n < STEPS and now >= self.plan.start_ms + n * PERIOD_MS + AGE_MS:
                self._fault = "pose_gap"
            self._last_time = now
        return self._result()

    def add(self, x: Sample, *, now_ms: int):
        if not self._fault:
            now = natural(now_ms)
            try:
                target = self._validate(x, now)
                self._score = self._detector.observe(
                    x.measured, target, x.previous, self.plan.goal
                )
                self._expires = x.taken.expires(AGE_MS)
                if self._score > self._detector.threshold and self._alarm is None:
                    self._alarm = x.taken.ms
            except ValueError as e:
                self._fault = str(e) or "invalid_sample"
            self._last_time = now
        return self._result()
