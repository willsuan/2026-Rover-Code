"""Measurement-only side of the simulated trial, with no route input."""

from __future__ import annotations
from dataclasses import dataclass

import numpy as np

from rover_replay import rate_stream as R
from rover_replay.geometry import Pose
from rover_replay.local_motion import LOCATIONS
from rover_replay.records import natural
from wheel_localization import signals as S


@dataclass(frozen=True)
class Config:
    layout: str
    method: str


ARMS = {
    "fix": None,
    "queue": Config("none", "average"),
    "commands": Config("none", "mixed"),
    "rear": Config("rear", "mixed"),
    "four": Config("four", "mixed"),
    "average": Config("six", "average"),
    "median": Config("six", "median"),
    "mixed": Config("six", "mixed"),
}


def noise(seed, index, length):
    """One separate stationary sample and paired acquisition errors."""
    rng = np.random.default_rng([natural(seed), 40963, natural(index)])
    bias = rng.normal(size=7) * S.OFFSET_STD
    readings = bias + rng.normal(size=(R.ZERO + length + 1, 7)) * S.RATE_STD
    return readings[: R.ZERO], readings[R.ZERO :]


def map_position(initial, relative):
    """Rotate local dead reckoning into the original survey."""
    x, y = initial.point(relative.x, relative.y)
    return np.array([x, y, initial.yaw + relative.yaw])


class Receiver:
    def __init__(self, session, configuration, start, stationary):
        self.config = configuration
        profile = R.Launch(
            session, "simulated-rates", "placeholder", configuration.layout, 1, 0
        )
        self.launch = profile.key
        self.initial = Pose(*map(float, start))
        self.stream = R.Stream(profile, configuration.method)
        self.layout = LOCATIONS[configuration.layout]
        self.tick = 0
        if stationary.shape != (R.ZERO, len(self.layout) + 1):
            raise ValueError("stationary layout")
        for w in stationary:
            self.submit((0.0, 0.0), w)

    def submit(self, request, rates):
        """Only the selected channels and a completed request cross here."""
        i = self.tick
        t = R.Stamp(1, i * R.TICK_MS)
        observation = R.Reading(
            self.launch,
            self.layout,
            i,
            t,
            t.ms,
            True,
            i <= R.ZERO,
            tuple(map(float, request)),
            tuple(map(float, rates[:-1])),
            float(rates[-1]),
        )
        result = self.stream.add(observation, now_ms=t.ms)
        if result.fault:
            raise ValueError("unusable synthetic sample " + result.fault)
        self.tick += 1
        if i > R.ZERO and (i - R.ZERO) % R.BLOCK == 0:
            if not result.current(self.launch, t.ms) or result.measured_ms != t.ms:
                raise ValueError("missing motion update")
            return map_position(self.initial, result.motion.pose)
        return None


def selected(config):
    return [*S.VISIBLE[config.layout], 6]
