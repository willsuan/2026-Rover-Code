"""Register one optical center at capture time, emitting a separate map position."""

from __future__ import annotations

from dataclasses import dataclass
import math
from collections import deque

from rover_replay.records import natural, identifier, finite
from .alignment import Tie, Alignment, Transform

SECOND = 1_000_000
MAX_LAG = 2 * SECOND
GAP = 3 * SECOND
BUFFER = 6 * SECOND


@dataclass(frozen=True)
class Source:
    epoch: int
    frame: str
    datum: str
    receiver: str

    def __post_init__(self):
        natural(self.epoch, 1)
        for v in (self.frame, self.datum, self.receiver):
            identifier(v)


@dataclass(frozen=True)
class Point:
    source: Source
    index: int
    capture_us: int
    receipt_us: int
    east: float
    north: float
    sigma_m: float

    def __post_init__(self):
        if not isinstance(self.source, Source):
            raise ValueError("position identity")
        for v in (self.index, self.capture_us, self.receipt_us):
            natural(v)
        if not finite(self.east, self.north, self.sigma_m):
            raise ValueError("non-finite anchor")


@dataclass(frozen=True)
class Update:
    index: int
    time_us: int
    local: complex
    estimated: complex
    transform: Transform
    displaced_m: float
    reasons: tuple[str, ...]
    last_fix_us: int | None


class Register:
    """Fixes refer to an already observed camera slot, never a future or nearest slot."""

    def __init__(self, method, source, start_us, local=0j, target=0j, *, sigma_m=0.015):
        if not isinstance(source, Source) or not 0.005 <= sigma_m <= 1.0:
            raise ValueError("invalid registration source")
        self.source = source
        self.time = natural(start_us)
        self.index = 0
        self.pending = deque()
        self.last_capture = self.last_receipt = self.time
        self.last_fix = None
        self.current = complex(local)
        if not math.isfinite(abs(self.current) + abs(target)):
            raise ValueError("invalid initial position")
        self.map = Alignment(
            method, Tie(self.time, 0.0, self.current, complex(target), sigma_m)
        )
        self.distance = 0.0
        self.fault = False

    def _receive(self, p):
        if p.source != self.source:
            return "identity"
        if p.receipt_us > self.time or p.receipt_us < p.capture_us:
            return "future"
        if p.capture_us <= self.last_capture or p.receipt_us < self.last_receipt:
            return "order"
        if p.receipt_us - p.capture_us >= MAX_LAG or self.time - p.receipt_us > GAP:
            return "expired"
        if not 0.005 <= p.sigma_m <= 1.0 or max(abs(p.east), abs(p.north)) > 1.0e7:
            return "quality"
        for i, t, d, x in reversed(self.pending):
            if i == p.index and p.capture_us == t:
                self.last_capture = p.capture_us
                self.last_receipt = p.receipt_us
                reason = self.map.correct(
                    Tie(t, d, x, complex(p.east, p.north), p.sigma_m)
                )
                if reason == "used":
                    self.last_fix = t
                return reason
        return "missing_capture"

    def push(self, index, time_us, position, fixes=()):
        if self.fault:
            raise ValueError("interrupted alignment")
        self.fault = True
        if (
            natural(index) != self.index + 1
            or not 0 < natural(time_us) - self.time <= GAP
            or not math.isfinite(abs(position))
            or abs(position - self.current) > 2.0
        ):
            raise ValueError("disconnected motion")
        self.distance += abs(position - self.current)
        self.time = time_us
        self.index = index
        self.current = complex(position)
        self.pending.append((index, time_us, self.distance, self.current))
        while self.pending[0][1] < time_us - BUFFER or len(self.pending) > 1024:
            self.pending.popleft()
        old = self.map.transform(self.current)
        reasons = []
        for item in fixes:
            if not isinstance(item, Point):
                raise ValueError("unexpected anchor type")
            reasons.append(self._receive(item))
        value = self.map.transform(self.current)
        if not math.isfinite(abs(value)):
            raise ValueError("invalid corrected position")
        self.fault = False
        return Update(
            index,
            time_us,
            self.current,
            value,
            self.map.transform,
            abs(value - old),
            tuple(reasons),
            self.last_fix,
        )
