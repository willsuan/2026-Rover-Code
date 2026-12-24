"""Read one short synchronized recording. Faults discard the running estimate."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np

from .clock import Stamp
from .records import natural, identifier, canonical, digest
from .local_motion import Reader, Step, LOCATIONS, PROFILE, MAX_BLOCKS, _checked

TICK_MS = 20
ZERO = 100
BLOCK = 5
LAST = ZERO + MAX_BLOCKS * BLOCK


@dataclass(frozen=True, slots=True)
class Launch:
    """One mounting, sensor identity and known channel order per recording."""

    run: str
    source: str
    calibration: str
    layout: str
    epoch: int
    first_ms: int

    def __post_init__(self):
        for s in (self.run, self.source, self.calibration):
            identifier(s)
        natural(self.epoch, 1)
        natural(self.first_ms, 0, 2**63 - 1 - (LAST + 1) * TICK_MS)
        if type(self.layout) is not str or self.layout not in LOCATIONS:
            raise ValueError("motion_layout")

    @property
    def key(self):
        return digest(canonical([PROFILE, asdict(self), LOCATIONS[self.layout]]))


@dataclass(frozen=True, slots=True)
class Reading:
    launch: str
    channels: tuple[str, ...]
    index: int
    taken: Stamp
    received_ms: int
    healthy: bool
    known_stationary: bool
    request: tuple[float, float]
    rates: tuple[float, ...]
    horizontal_yaw_rad_s: float


@dataclass(frozen=True, slots=True)
class Review:
    launch: str
    consumed: int
    fault: str
    checked_ms: int
    measured_ms: int | None
    expires_ms: int | None
    motion: Step | None

    def current(self, launch, now_ms):
        return (
            type(launch) is str
            and launch == self.launch
            and not self.fault
            and self.motion is not None
            and self.checked_ms <= natural(now_ms) < self.expires_ms
        )


class Stream:
    """Exactly one sample per 20 ms and one new estimate per complete 100 ms.

    No interpolation or replay across gaps. A zero requires independent
    evidence of rest. Entries alone cannot prove synchronization or polarity.
    """

    def __init__(self, profile: Launch, method="mixed"):
        if type(profile) is not Launch:
            raise ValueError("missing_launch")
        self._id = profile.key
        self._profile = profile
        self._channels = LOCATIONS[profile.layout]
        self._reader = Reader(profile.layout, method)
        self._n = 0
        self._last = 0
        self._received = 0
        self._motion = None
        self._fault = ""
        self._expires = None
        self._at = None
        self._zero = np.zeros((ZERO, 1 + len(self._channels)))
        self._previous = None
        self._sum = np.zeros(3 + len(self._channels))

    def _sample(self, x, now):
        if (
            type(x) is not Reading
            or type(x.launch) is not str
            or x.launch != self._id
            or type(x.taken) is not Stamp
            or type(x.channels) is not tuple
            or not all(type(c) is str for c in x.channels)
            or x.channels != self._channels
        ):
            raise ValueError("rate_binding")
        if self._n > LAST or natural(x.index) != self._n:
            raise ValueError("rate_order")
        if (
            x.taken.epoch != self._profile.epoch
            or x.taken.ms != self._profile.first_ms + x.index * TICK_MS
            or not max(x.taken.ms + x.taken.error_ms, self._received)
            <= natural(x.received_ms)
            <= now
            < x.taken.expires(TICK_MS)
        ):
            raise ValueError("rate_clock")
        if x.healthy is not True or type(x.known_stationary) is not bool:
            raise ValueError("rate_health")
        _checked(x.request, 2, 1.20001)
        _checked(x.rates, len(self._channels), 80.0)
        _checked((x.horizontal_yaw_rad_s,), 1, 20.0)
        v = np.array((*x.rates, x.horizontal_yaw_rad_s), dtype=float)
        if x.index <= ZERO:
            if (
                not x.known_stationary
                or any(x.request)
                or abs(v[-1]) > 0.075
                or any(abs(z) > 0.35 for z in v[:-1])
            ):
                raise ValueError("rate_origin")
            if x.index < ZERO:
                self._zero[x.index] = v
                return
            # Bounds are fixture hypotheses, distinct from the sensor range.
            self._offset = self._zero.mean(0)
            if abs(self._offset[-1]) > 0.025 or any(
                abs(z) > 0.12 for z in self._offset[:-1]
            ):
                raise ValueError("rate_bias")
            self._previous = v - self._offset
            return
        v -= self._offset
        if abs(v[-1]) > 20 or any(abs(z) > 80 for z in v[:-1]):
            raise ValueError("corrected_rate")
        self._sum[:2] += x.request
        self._sum[2:] += 0.5 * (self._previous + v)
        self._previous = v
        if (x.index - ZERO) % BLOCK == 0:
            mean = (self._sum / BLOCK).tolist()
            self._motion = self._reader.feed(
                tuple(mean[:2]), tuple(mean[2:-1]), mean[-1]
            )
            self._sum.fill(0)
            self._expires = x.taken.expires(BLOCK * TICK_MS)
            self._at = x.taken.ms

    def _report(self):
        valid = (
            not self._fault and self._motion is not None and self._last < self._expires
        )
        until = self._expires
        if valid and self._n <= LAST:
            until = min(until, self._profile.first_ms + (self._n + 1) * TICK_MS)
        return Review(
            self._id,
            self._n,
            self._fault,
            self._last,
            self._at,
            until if valid else None,
            self._motion if valid else None,
        )

    def check(self, now_ms):
        if not self._fault:
            try:
                now = natural(now_ms)
            except ValueError:
                self._fault = "invalid_check_time"
                return self._report()
            if now < self._last:
                self._fault = "time_reversed"
            elif (
                self._n <= LAST
                and now >= self._profile.first_ms + (self._n + 1) * TICK_MS
            ):
                self._fault = "missing_rate"
            self._last = now
        return self._report()

    def add(self, x: Reading, *, now_ms):
        if not self._fault:
            try:
                now = natural(now_ms)
                if now < self._last:
                    raise ValueError("time_reversed")
                self._last = now
                self._sample(x, now)
                self._received = x.received_ms
                self._n += 1
            except ValueError as e:
                self._fault = str(e) or "invalid_rate"
        return self._report()
