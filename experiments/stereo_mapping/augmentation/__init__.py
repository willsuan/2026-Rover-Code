"""Controlled, equal-update stress tests for temporal stereo prediction."""

from dataclasses import dataclass
from time import perf_counter_ns, process_time_ns

TRAIN = (211, 223, 227, 229)
DEV = (233, 239)
TEST = (251, 257, 263, 269, 271, 277)
STARTS = (0, 34, 68)
LENGTH = 16
ENVIRONMENTS = ("clean", "lighting", "haze", "sensor", "compound")
ARMS = ("repeat", "global", "spatial")


@dataclass(frozen=True)
class Timer:
    clock: int
    cpu: int

    @classmethod
    def start(cls):
        return cls(perf_counter_ns(), process_time_ns())

    def milliseconds(self):
        return dict(
            wall=(perf_counter_ns() - self.clock) * 1e-6,
            cpu=(process_time_ns() - self.cpu) * 1e-6,
        )
