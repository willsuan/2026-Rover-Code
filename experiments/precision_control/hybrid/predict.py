"""A bounded speed forecast between adjacent optical measurements.

There is no camera, scene, controller, reference path or hidden motor parameter
in this module. Each update consumes just the next completed interval.
"""

from __future__ import annotations

import numpy as np
from rover_dynamics.observations import PAST, check
from rover_replay.records import natural
from visual_response import response as R, window

METHODS = ("native", "constant", "fixed", "identified", "blend", "conditioned")
LIMIT = 0.30
MAXIMUM = 9
NOISE = 0.06


def available(support):
    if (
        type(support) is not np.ndarray
        or support.ndim != 1
        or support.dtype != bool
        or len(support) > PAST
    ):
        raise ValueError("invalid support history")
    return len(support) >= 8 and support[-1] and support[-10:].sum() >= 8


def prefix(actions, velocities):
    n = len(actions)
    if not 1 <= n <= PAST:
        raise ValueError("need a completed pre-loss history")
    check("completed actions", actions, (n, 2), 1.20001)
    check("estimated velocities", velocities, (n, 3), 12.0)

    def recent(x):
        v = np.zeros((1, PAST, x.shape[1]), "f4")
        v[0, -n:] = x
        return v

    return window.History(recent(actions), recent(velocities))


def update(mean, covariance, observed):
    """Moment matching for independent left/right modes with a noisy gyro."""
    forward = mean[:, -1].mean()
    cross = (covariance[1, -1] - covariance[0, -1]) / 4
    angular = covariance.sum(0) / 4 + NOISE**2 * np.eye(len(observed))
    error = observed - 0.5 * (mean[1] - mean[0])
    limit = 3 * np.sqrt(angular.diagonal())
    return forward + cross @ np.linalg.solve(angular, np.clip(error, -limit, limit))


class Forecast:
    """Freeze the pre-loss lag fit and advance through at most nine 100 ms blocks."""

    def __init__(self, method, actions, velocities):
        if method not in METHODS:
            raise ValueError("unknown gap forecast")
        previous = prefix(actions, velocities)
        self.method = method
        self._age = 0
        self._failed = False
        self._last = float(previous.motion[0, -1, 0])
        if method in ("native", "constant"):
            return
        grid, belief = R.identify(previous, fixed=method == "fixed")
        self._grid = grid
        self._mass = belief.weight[0]
        self._gain = belief.gain[0]
        self._initial = R.modes(previous.motion[0, -1].astype(float))
        self._actions = np.zeros((2, R.PENDING + MAXIMUM))
        self._actions[:, : R.PENDING] = previous.actions[0, -R.PENDING :].T
        self._turn = np.zeros(MAXIMUM)
        self._modes = np.zeros((2, len(grid.delay), MAXIMUM))

    def _predict(self, age, request, prior):
        if self.method == "native":
            return float(prior[0])
        if self.method == "constant":
            return self._last
        g = self._grid
        m = R.PENDING + age
        self._actions[:, m - 1] = request
        self._turn[age - 1] = float(prior[2]) * R.HALF_WIDTH
        drive = self._actions[:, :m] @ g.drive[:, age - 1, :m].T
        self._modes[:, :, age - 1] = (
            self._gain * drive + self._initial[:, None] * g.carry[:, age - 1]
        )
        paths = self._modes[:, :, :age]
        mean = (self._mass[:, :, None] * paths).sum(1)
        if self.method == "conditioned":
            centered = paths - mean[:, None, :]
            covariance = (self._mass[:, :, None] * centered).transpose(
                0, 2, 1
            ) @ centered
            return update(mean, covariance, self._turn[:age])
        y = mean[:, -1].mean()
        return 0.5 * (y + float(prior[0])) if self.method == "blend" else y

    def advance(self, age, request, prior):
        """Return forward speed only. Heading and lateral velocity stay untouched."""
        if self._failed:
            raise ValueError("aborted forecast")
        self._failed = True
        if natural(age, 1, MAXIMUM) != self._age + 1:
            raise ValueError("out of sequence")
        check("issued request", request, (2,), 1.20001)
        check("no-image motion", prior, (3,), 12.0)
        v = self._predict(age, request.astype("f4"), prior)
        if not np.isfinite(v):
            raise ValueError("nonfinite forecast")
        baseline = float(prior[0])
        self._age = age
        self._failed = False
        return float(np.clip(v, baseline - LIMIT, baseline + LIMIT))
