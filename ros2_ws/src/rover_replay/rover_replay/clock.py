"""Conservative translation of recorded device stamps to local milliseconds."""

from __future__ import annotations

from dataclasses import dataclass
import math

from .records import natural


@dataclass(frozen=True, slots=True)
class Stamp:
    epoch: int
    ms: int
    error_ms: int = 0

    def __post_init__(self):
        natural(self.epoch, 1)
        natural(self.ms)
        natural(self.error_ms, 0, 2)

    def age(self, now: int, epoch: int) -> int:
        if self.epoch != natural(epoch, 1) or natural(now) < self.ms:
            raise ValueError("future stamp or wrong epoch")
        return now - self.ms + self.error_ms

    def expires(self, ttl_ms: int) -> int:
        return self.ms + natural(ttl_ms, 1) - self.error_ms


@dataclass(frozen=True, slots=True)
class ClockMap:
    epoch: int
    base: int
    end: int
    local_base: int
    scale: float
    offset: float
    error_ms: int

    @classmethod
    def fit(
        cls,
        epoch: int,
        train: list[tuple[int, int]],
        holdout: list[tuple[int, int]],
        *,
        pairing_error_ms: float = 0.25,
    ) -> ClockMap:
        """Fit offline from correspondences, using later pairs for an independent screen.

        Bounds include pairing error and half a tick of rounding. Calibrations
        are valid only inside the recorded interval. The residual screen cannot
        establish actual oscillator bounds or transport asymmetry.
        """
        natural(epoch, 1)
        if len(train) < 4 or len(holdout) < 2 or not 0 <= pairing_error_ms <= 2:
            raise ValueError("insufficient clock qualification")
        pairs = train + holdout
        for x, y in pairs:
            natural(x)
            natural(y)
        if any(c <= a or d <= b for (a, b), (c, d) in zip(pairs, pairs[1:])):
            raise ValueError("clock discontinuity")
        x0, y0 = train[0]
        mx = sum(a - x0 for a, _ in train) / len(train)
        my = sum(b - y0 for _, b in train) / len(train)
        scale = sum((a - x0 - mx) * (b - y0 - my) for a, b in train) / sum(
            (a - x0 - mx) ** 2 for a, _ in train
        )
        offset = my - scale * mx
        residual = max(abs((a - x0) * scale + offset - (b - y0)) for a, b in pairs)
        error = math.ceil(residual + pairing_error_ms + 0.5)
        if not 0.999 <= scale <= 1.001 or error > 2:
            raise ValueError("drift or withheld residual exceeds fixture limit")
        return cls(epoch, x0, pairs[-1][0], y0, scale, offset, error)

    def translate(self, epoch: int, device_ms: int) -> Stamp:
        if (
            natural(epoch, 1) != self.epoch
            or not self.base <= natural(device_ms) <= self.end
        ):
            raise ValueError("unqualified clock interval")
        return Stamp(
            epoch,
            self.local_base + round((device_ms - self.base) * self.scale + self.offset),
            self.error_ms,
        )
