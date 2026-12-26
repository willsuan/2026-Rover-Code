"""A bounded delayed-label monitor. One instance per contiguous recording."""

from __future__ import annotations
from collections import deque
from dataclasses import dataclass
import math
from .radius import LEVEL, MAXIMUM, MINIMUM

METHODS = (
    "fixed",
    "scaled",
    "tracking",
    "rolling",
    "disagreement",
    "conditional",
    "adaptive",
)
MEMORY = 32
WARM = 4
GAIN = 0.05
NS = 1_000_000_000
EXPIRE = 10 * NS
HORIZON = 2 * NS
TOLERANCE = 50_000_000


def clock(t):
    if type(t) is not int or not 0 <= t <= 8_000_000_000_000_000_000:
        raise ValueError("clock must use nonnegative integer nanoseconds")
    return t


def positive(x, *, zero=False):
    if type(x) is not float or not math.isfinite(x) or x < 0 or (not zero and x == 0):
        raise ValueError("invalid distance")
    return x


def bound(x):
    return min(MAXIMUM, max(MINIMUM, x))


def corrected(scores, val, *, clip=True):
    if not scores:
        return val
    x = sorted([1.0] * WARM + list(scores))
    ratio = x[math.ceil(LEVEL * (len(x) - 1))]
    if clip:
        ratio = min(4.0, max(0.5, ratio))
    return bound(val * ratio)


@dataclass(frozen=True)
class Issued:
    when: int
    feedback: int
    fixed: float
    scaled: float
    tracking: float
    rolling: float
    disagreement: float
    conditional: float
    adaptive: float


class Monitor:
    """No access to later sensor data at issue. Never score a revised prediction.

    Timestamp ties belong to issue first, before any feedback at the same time.
    Reports must arrive in clock order, even if captures did not.
    """

    def __init__(self, fixed, delay):
        self.fixed = positive(fixed)
        self.tracking = bound(fixed)
        self.delay = clock(delay)
        if self.delay > EXPIRE - HORIZON - TOLERANCE:
            raise ValueError("delay outlasts memory")
        self.recent = {
            name: deque(maxlen=MEMORY) for name in ("fixed", "scaled", "conditional")
        }
        self.pending = {}
        self.labels = 0
        self.last = -1
        self.expired = 0
        self.invalid = 0

    def issue(self, now, scaled, conditional):
        if clock(now) <= self.last:
            raise ValueError("non-increasing issue clock or feedback tie")
        positive(scaled)
        positive(conditional)
        for t in list(self.pending):
            if t + EXPIRE < now:
                del self.pending[t]
                self.expired += 1
        if len(self.pending) >= 128:
            raise ValueError("outstanding forecast limit")
        p = Issued(
            now,
            self.labels,
            self.fixed,
            scaled,
            self.tracking,
            corrected(self.recent["fixed"], self.fixed, clip=False),
            corrected(self.recent["scaled"], scaled),
            conditional,
            corrected(self.recent["conditional"], conditional),
        )
        self.pending[now] = p
        self.last = now
        return p

    def receive(self, now, issued, captured, distance, *, valid):
        """Accept one trusted measured residual for exactly one issued prediction."""
        if (
            clock(now) < self.last
            or clock(issued) not in self.pending
            or type(valid) is not bool
        ):
            raise ValueError("late event, unmatched, duplicate or unmarked label")
        if (
            abs(clock(captured) - issued - HORIZON) > TOLERANCE
            or now < captured + self.delay
        ):
            raise ValueError("wrong endpoint or premature feedback")
        if now > issued + EXPIRE:
            raise ValueError("expired measurement")
        out = self.pending[issued]
        if valid:
            positive(distance, zero=True)
            ratios = {name: distance / getattr(out, name) for name in self.recent}
            if not all(map(math.isfinite, ratios.values())):
                raise ValueError("invalid ratio")
            self.tracking = bound(
                self.tracking + GAIN * (float(distance > out.tracking) - (1 - LEVEL))
            )
            for name, q in self.recent.items():
                q.append(ratios[name])
            self.labels += 1
        else:
            self.invalid += 1
        del self.pending[issued]
        self.last = now
