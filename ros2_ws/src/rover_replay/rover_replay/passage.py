"""Require a complete trip record before reporting an offline arrival.

A camera can describe the current pose. It cannot certify the preceding
route. These records carry the event history of a separate monitor at a
higher rate than the route manager. They never request an actuator state.
"""

from __future__ import annotations

from dataclasses import dataclass
from .clock import Stamp
from .records import identifier, natural

PERIOD_MS = 20
STEP_MS = 2
SAMPLES = PERIOD_MS // STEP_MS + 1
FULL = (1 << SAMPLES) - 1
TTL_MS = 40


@dataclass(frozen=True, slots=True)
class Trip:
    """The expected time bounds come from outside the event stream."""

    run: str
    generation: int
    epoch: int
    source: str
    begin_ms: int
    stop_ms: int
    marker: int

    def __post_init__(self):
        identifier(self.run)
        identifier(self.source)
        natural(self.generation, 1)
        natural(self.epoch, 1)
        natural(self.marker, 0, 49)
        natural(self.begin_ms)
        natural(self.stop_ms, self.begin_ms + PERIOD_MS)
        duration = self.stop_ms - self.begin_ms
        if duration % PERIOD_MS or duration > 600000:
            raise ValueError("passage duration")

    @property
    def count(self):
        return (self.stop_ms - self.begin_ms) // PERIOD_MS


@dataclass(frozen=True, slots=True)
class Receipt:
    trip: Trip
    sequence: int
    end: Stamp
    received_ms: int
    sampled: int  # One observation bit per tap in [0, 2, ..., 20] ms.
    events: int  # Every high-rate event bit persists to the next report.
    healthy: bool


@dataclass(frozen=True, slots=True)
class Terminal:
    """The independently associated, expiring visual decision."""

    trip: Trip
    observed: Stamp
    checked_ms: int
    expires_ms: int
    indicated: bool
    held: bool


@dataclass(frozen=True, slots=True)
class Review:
    trip: Trip
    reason: str
    received: int
    event_ms: int | None
    checked_ms: int
    expires_ms: int

    def current(self, trip, now_ms):
        return (
            self.trip == trip
            and not self.reason
            and self.checked_ms <= natural(now_ms) < self.expires_ms
        )


class Passage:
    """One ordered trip, with no retry, skip-ahead or in-place reset."""

    def __init__(self, trip: Trip):
        if type(trip) is not Trip:
            raise ValueError("passage binding")
        self.trip = trip
        self._n = 0
        self._received = trip.begin_ms
        self._expires = 0
        self._reason = ""
        self._event = None
        self._closed = False

    def add(self, sample: Receipt):
        if self._closed:
            raise ValueError("closed passage")
        if self._reason:
            return False
        try:
            self._ingest(sample)
        except ValueError as e:
            self._reason = str(e) or "invalid_record"
        return not self._reason

    def _ingest(self, r):
        if type(r) is not Receipt or r.trip != self.trip or type(r.end) is not Stamp:
            raise ValueError("event_binding")
        idx = natural(r.sequence, 1)
        if (
            idx != self._n + 1
            or idx > self.trip.count
            or r.end.ms != self.trip.begin_ms + idx * PERIOD_MS
            or r.end.epoch != self.trip.epoch
        ):
            raise ValueError("event_order")
        now = natural(r.received_ms)
        if now < max(self._received, r.end.ms + r.end.error_ms) or now >= r.end.expires(
            TTL_MS
        ):
            raise ValueError("event_clock")
        if r.healthy is not True:
            raise ValueError("event_monitor")
        observed = natural(r.sampled, 0, FULL)
        bits = natural(r.events, 0, FULL)
        self._n = idx
        self._received = now
        self._expires = r.end.expires(TTL_MS)
        if bits:
            if bits & ~observed:
                raise ValueError("event_coverage")
            first = (bits & -bits).bit_length() - 1
            self._event = r.end.ms - PERIOD_MS + first * STEP_MS
            raise ValueError("route_event")
        if observed != FULL:
            raise ValueError("event_coverage")

    def close(self, terminal: Terminal, *, now_ms: int):
        if self._closed:
            raise ValueError("closed passage")
        self._closed = True
        try:
            now = natural(now_ms)
            expiry = self._review(terminal, now)
        except ValueError as e:
            return Review(
                self.trip,
                self._reason or str(e) or "unknown",
                self._n,
                self._event,
                0,
                0,
            )
        return Review(self.trip, "", self._n, None, now, expiry)

    def _review(self, t, now):
        if self._reason:
            raise ValueError(self._reason)
        if self._n != self.trip.count:
            raise ValueError("incomplete_route")
        if (
            type(t) is not Terminal
            or t.trip != self.trip
            or type(t.observed) is not Stamp
        ):
            raise ValueError("stop_binding")
        if t.held is not False:
            raise ValueError("hold")
        if t.indicated is not True:
            raise ValueError("unconfirmed")
        if (
            t.observed.epoch != self.trip.epoch
            or t.observed.ms != self.trip.stop_ms
            or not t.observed.ms + t.observed.error_ms <= natural(t.checked_ms) <= now
            or now < self._received
        ):
            raise ValueError("stop_clock")
        expiry = min(self._expires, natural(t.expires_ms), t.observed.expires(TTL_MS))
        if now >= expiry:
            raise ValueError("stale_review")
        return expiry
