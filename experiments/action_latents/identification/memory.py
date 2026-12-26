"""Transform a historical pad measurement into query-specific response changes.

The future actuator demand is known. There is no observation of the future.
The memory contains a posterior mode mean and a covariance reduction.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from rover_dynamics.observations import check
from rover_dynamics.response import design as windows
from ..missing_rates import response
from .. import portable
from . import design, pad

NAMES = ("empty", *design.NAMES)
STEPS = np.arange(4, 20, 5)


@dataclass(frozen=True)
class Memory:
    modes: np.ndarray
    reduction: np.ndarray

    def __post_init__(self):
        n = len(self.modes)
        if n not in (1, 5):
            raise ValueError("single memory or full set")
        check("response memory", self.modes, (n, response.RANK), 100)
        check(
            "information matrix",
            self.reduction,
            (n, response.RANK, response.RANK),
            1.0001,
        )

    def take(self, index):
        if type(index) is not int or not 0 <= index < len(self.modes):
            raise ValueError("unknown test")
        return Memory(self.modes[index : index + 1], self.reduction[index : index + 1])

    @classmethod
    def empty(cls):
        p = response.RANK
        return cls(np.zeros((1, p)), np.zeros((1, p, p)))


@dataclass(frozen=True)
class Instrument:
    family: response.Family
    expected: np.ndarray
    update: np.ndarray
    reduction: np.ndarray

    @classmethod
    def load(cls, family):
        controls = pad.configuration()[:, :20]
        h = design.observation(family, controls)
        expected = response.lags(controls) @ family.mean[:, 0]
        gain = np.linalg.solve(h @ h.transpose(0, 2, 1) + design.NOISE, h).transpose(
            0, 2, 1
        )
        return cls(family, expected, gain, gain @ h)

    def condition(self, name, gyro):
        if name not in design.NAMES:
            raise ValueError("unknown historical input")
        check("calibration gyro", gyro, (20,), 8.0)
        i = design.NAMES.index(name)
        return Memory(
            (self.update[i] @ (gyro - self.expected[i]))[None],
            self.reduction[i : i + 1],
        )

    def all_cases(self, gyro):
        check("calibration gyros", gyro, (4, 20), 8.0)
        tests = [Memory.empty()] + [
            self.condition(k, g) for k, g in zip(design.NAMES, gyro, strict=True)
        ]
        return Memory(
            np.concatenate([a.modes for a in tests]),
            np.concatenate([a.reduction for a in tests]),
        )


def basis(family, past, plans):
    """Map each mode to four physical effects at each of the four horizons."""
    check("recent commands", past, (20, 2), 1.200001)
    portable.check_menu(plans)
    prefix = np.broadcast_to(past[1 - response.TAPS :], (7, response.TAPS - 1, 2))
    x = windows(np.concatenate([prefix, plans], axis=1), response.TAPS)
    nominal = x @ family.mean
    motion = np.einsum("ntp,pcd->ntcd", x, family.modes)

    def kinematics(r):
        speed = r[:, :, 1:].mean(2)
        yaw = r[:, :, 0]
        return np.stack(
            [speed.cumsum(1) * 0.1, yaw.cumsum(1) * 0.1, speed, yaw], axis=2
        )[:, STEPS]

    return kinematics(nominal), kinematics(motion)


def condition_features(factors, memory):
    """One query and one or five alternative past tests, never multiple at once."""
    if factors.shape != (7, 4, 4, response.RANK) or not np.isfinite(factors).all():
        raise ValueError("wrong physical basis")
    scaled = factors / np.array([0.05, 0.07, 0.05, 0.08])[:, None]
    flat = scaled.reshape(-1, response.RANK)
    change = (memory.modes @ flat.T).reshape(len(memory.modes), 7, 4, 4)
    gain = np.einsum("mp,spq,mq->sm", flat, memory.reduction, flat, optimize=True)
    uncertainty = np.sqrt(np.maximum(gain, 0.0)).reshape(change.shape)
    return np.concatenate([change, uncertainty], axis=-1)


def shared(nominal, past, plans, base):
    """The same causal fields for every memory candidate."""
    check("frozen forecast", base, (7, 4, 5), 10.0)
    speed = plans[:, STEPS].mean(2)
    turn = (plans[:, STEPS, 1] - plans[:, STEPS, 0]) * 0.5
    x, y, yaw, slip, tilt = np.moveaxis(base, 2, 0)
    arc, rotation, v, w = np.moveaxis(nominal, 2, 0)
    rms = np.sqrt(np.mean(past**2, axis=0))
    v0, t0 = past[-1].mean(), 0.5 * (past[-1, 1] - past[-1, 0])

    def expand(value):
        return np.full_like(x, value)

    return np.stack(
        [
            (speed - 0.67) * 5,
            turn * 4,
            arc,
            rotation * 4,
            v,
            3 * w,
            (x - arc) * 8,
            y * 8,
            (yaw - rotation) * 5,
            slip * 7,
            tilt * 8,
            expand(rms.mean() * 5),
            expand((rms[1] - rms[0]) * 8),
            expand(v0 * 8),
            expand(t0 * 5),
        ],
        axis=2,
    ).astype("<f4")


COMMON = 15
MEMORY = 8
CHANNELS = COMMON + MEMORY
SIGN = np.array(
    [1, -1, 1, -1, 1, -1, 1, -1, -1, 1, 1, 1, -1, 1, -1, 1, -1, 1, -1, 1, 1, 1, 1],
    dtype="<f4",
)
SIGN.flags.writeable = False


def encode(family, memory, past, plans, base):
    nominal, H = basis(family, past, plans)
    adjustment = condition_features(H, memory)
    common = shared(nominal, past, plans, base)
    values = np.concatenate(
        [np.broadcast_to(common, (*adjustment.shape[:-1], COMMON)), adjustment], axis=-1
    ).astype("<f4")
    check(
        "motion adjustment fields", values, (len(memory.modes), 7, 4, CHANNELS), 100.0
    )
    return values
