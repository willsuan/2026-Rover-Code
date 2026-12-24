"""Causal impulse responses for an explicitly delayed first-order actuator."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from rover_dynamics.observations import FUTURE, TAIL, DT

DELAY = np.arange(11, dtype=float) * 0.02
TAU = np.array([0.03, 0.045, 0.065, 0.09, 0.12, 0.155, 0.195, 0.24, 0.29, 0.35, 0.43])
DELAY.flags.writeable = TAU.flags.writeable = False
HORIZON = FUTURE + TAIL
PAST_INPUTS = 2


@dataclass(frozen=True)
class Coefficients:
    initial: np.ndarray  # [mode,time]
    control: np.ndarray  # [mode,time,2 + horizon]


def positive(t):
    return np.maximum(t, 0.0)


def filters(delay, tau, length=HORIZON):
    """End velocity and continuous block mean given measured initial velocity.

    The input vector starts with two pending commands from before time zero.
    Subtract their already-realized contribution at zero. The measured state
    absorbs all input history older than the longest modeled transport lag.
    """
    if (
        type(length) is not int
        or not 1 <= length <= HORIZON
        or delay.ndim != 1
        or delay.shape != tau.shape
        or not 1 <= len(delay) <= 4096
        or not np.isfinite(delay).all()
        or not np.isfinite(tau).all()
        or np.min(delay) < 0
        or np.max(delay) > PAST_INPUTS * DT
        or np.min(tau) < 0.005
        or np.max(tau) > 1.0
    ):
        raise ValueError("actuator response grid")
    d = delay[:, None, None]
    t = tau[:, None, None]
    end = np.arange(length + 1)[None, :, None] * DT
    release = np.arange(-PAST_INPUTS, length + 1)[None, None, :] * DT
    delta = positive(end - release - d)
    response = -np.expm1(-delta / t)
    impulse = -np.diff(response, axis=-1)
    decay = np.exp(-end / t)
    raw = impulse - decay * impulse[:, :1]
    average_decay = t * (-np.diff(decay, axis=1)) / DT
    primitive = delta - t * response
    average = (
        -np.diff(np.diff(primitive, axis=1), axis=-1) / DT
        - average_decay * impulse[:, :1]
    )
    endpoint = raw[:, 1:]
    # Remove round-off around exact delay boundaries. Ensure that no
    # future proposal can leak even one bit into an earlier prediction.
    active = np.arange(length + PAST_INPUTS) <= np.arange(length)[:, None] + PAST_INPUTS
    result = []
    for y, initial in ((endpoint, decay[:, 1:, 0]), (average, average_decay[:, :, 0])):
        controls = np.where(active, np.maximum(y, 0), 0.0)
        if not np.allclose(initial + controls.sum(axis=2), 1.0, atol=1e-12, rtol=1e-12):
            raise ValueError("response does not conserve constant input")
        controls.flags.writeable = initial.flags.writeable = False
        result.append(Coefficients(initial, controls))
    return tuple(result)


@dataclass(frozen=True)
class Grid:
    delay: np.ndarray
    tau: np.ndarray
    endpoint: Coefficients
    average: Coefficients


@lru_cache(maxsize=1)
def bank():
    d, t = np.meshgrid(DELAY, TAU, indexing="ij")
    d, t = d.flatten(), t.flatten()
    d.flags.writeable = t.flags.writeable = False
    return Grid(d, t, *filters(d, t))
