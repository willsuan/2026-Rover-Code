"""Delayed first-order response bank anchored on *mean* body velocity.

Input and velocity refer to the same completed 100 ms interval. Reusing an
endpoint filter here introduces half an interval of age. No wheel reading
or simulator constant enters this estimator.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import numpy as np

from rover_dynamics.motion import integrate
from rover_dynamics.observations import DT
from response_study.kernels import HORIZON, DELAY, TAU
from . import window

HALF_WIDTH = 0.89
GAIN = 0.956
PENDING = 3
FIT_STEPS = (1, 4)


@dataclass(frozen=True)
class Grid:
    delay: np.ndarray
    tau: np.ndarray
    decay: np.ndarray
    taps: np.ndarray
    drive: np.ndarray
    carry: np.ndarray


def kernels(delay, tau):
    """For each candidate, mean y[k] = a y[k-1] + sum b[j] u[k-j].

    The step response of mean motion has an exponential tail. Subtract
    that tail exactly, leaving four taps for delays through 200 ms.
    """
    if (
        delay.ndim != 1
        or delay.shape != tau.shape
        or not 1 <= len(delay) <= 1024
        or not np.isfinite(delay).all()
        or not np.isfinite(tau).all()
        or delay.min() < 0
        or delay.max() > 2 * DT
        or tau.min() < 0.01
        or tau.max() > 1
    ):
        raise ValueError("response parameters")
    d, t = delay.astype(float), tau.astype(float)
    a = np.exp(-DT / t)
    z = np.maximum(0.0, np.arange(6)[None, :] * DT - d[:, None])
    primitive = z + t[:, None] * np.expm1(-z / t[:, None])
    step = np.diff(primitive, axis=1) / DT
    impulse = np.diff(step, axis=1, prepend=np.zeros_like(step[:, :1]))
    b = impulse[:, :-1].copy()
    b[:, 1:] -= a[:, None] * impulse[:, :-2]
    if not np.allclose(a + b.sum(axis=1), 1.0, rtol=0.0, atol=1.0e-12):
        raise ValueError("nonconserving response")
    b = np.maximum(0.0, b)
    weights = np.zeros((len(d), HORIZON, HORIZON + PENDING))
    for k in range(HORIZON):
        if k:
            weights[:, k] = a[:, None] * weights[:, k - 1]
        weights[:, k, k : k + 4] += b[:, ::-1]
    carry = a[:, None] ** np.arange(1, HORIZON + 1)[None, :]
    if not np.allclose(weights.sum(axis=-1) + carry, 1.0, rtol=0.0, atol=1.0e-12):
        raise ValueError("integration error")
    for x in (d, t, a, b, weights, carry):
        x.flags.writeable = False
    return Grid(d, t, a, b, weights, carry)


@lru_cache(maxsize=1)
def bank():
    d, t = np.meshgrid(DELAY, TAU, indexing="ij")
    return kernels(d.ravel(), t.ravel())


def modes(y):
    """Work in forward plus/minus a scaled angular velocity for side symmetry."""
    turn = HALF_WIDTH * y[..., 2]
    return np.stack((y[..., 0] - turn, y[..., 0] + turn), axis=-1)


def regression(a, measured, horizon):
    g = bank()
    size = horizon + PENDING
    blocks = np.lib.stride_tricks.sliding_window_view(a, size, axis=1)
    blocks = blocks.transpose(0, 2, 1, 3)
    x = blocks.reshape(-1, size) @ g.drive[:, horizon - 1, :size].T
    x = x.reshape(*blocks.shape[:3], -1)
    v = measured.transpose(0, 2, 1)[..., None]
    y = v[:, :, size - 1 :] - g.carry[:, horizon - 1] * v[:, :, PENDING - 1 : -horizon]
    return x, y


@dataclass(frozen=True)
class Belief:
    weight: np.ndarray
    gain: np.ndarray
    stats: np.ndarray


def identify(h, *, fixed=False):
    n = len(h.actions)
    if n > 512:
        raise ValueError("condition at most 512 drives")
    if fixed:
        g = kernels(np.array([0.09]), np.array([0.19]))
        return g, Belief(
            np.ones((n, 2, 1)), np.full((n, 2, 1), GAIN), np.zeros((n, 2, 7))
        )
    g = bank()
    u = h.actions.astype(float)
    y = modes(h.motion.astype(float))
    terms = [regression(u, y, k) for k in FIT_STEPS]
    ridge = 0.25
    top = ridge * GAIN + sum((a * b).sum(axis=2) for a, b in terms)
    bottom = ridge + sum((a * a).sum(axis=2) for a, b in terms)
    gain = np.clip(top / bottom, 0.68, 1.21)
    score = ridge * (gain - GAIN) ** 2
    for a, b in terms:
        residual = abs(b - a * gain[:, :, None, :])
        d = 0.06
        score += np.where(residual < d, residual**2, 2 * d * residual - d * d).sum(
            axis=2
        )
    best = score.min(axis=-1, keepdims=True)
    scale = 0.018**2 + 0.057 * best
    prior = -0.5 * (((g.delay - 0.091) / 0.122) ** 2 + ((g.tau - 0.19) / 0.154) ** 2)
    logits = prior - 0.5 * (score - best) / scale
    weight = np.exp(logits - logits.max(axis=-1, keepdims=True))
    weight /= weight.sum(axis=-1, keepdims=True)

    def moments(x):
        avg = (weight * x).sum(-1)
        return avg, np.sqrt((weight * (x - avg[..., None]) ** 2).sum(-1))

    dims = sum(a.shape[2] for a, _ in terms)
    stats = np.stack(
        (
            *moments(g.delay),
            *moments(g.tau),
            *moments(gain),
            np.sqrt(best[..., 0] / dims),
        ),
        axis=-1,
    )
    return g, Belief(weight, gain, stats)


@dataclass(frozen=True)
class Forecast:
    path: np.ndarray
    twist: np.ndarray


@dataclass(frozen=True)
class State:
    history: window.History
    constant: np.ndarray  # [batch,2,30]
    response: np.ndarray  # [batch,2,30,30]
    stats: np.ndarray

    def means(self, plan):
        window.check(plan, len(self.constant))
        t = plan.shape[1]
        y = (
            self.response[:, :, :t, :t]
            @ plan.astype(float).transpose(0, 2, 1)[..., None]
        )
        return (self.constant[:, :, :t] + y[..., 0]).transpose(0, 2, 1)

    def predict(self, plan):
        s = self.means(plan)
        v = s.mean(axis=-1)
        turn = (s[..., 1] - s[..., 0]) / (2 * HALF_WIDTH)
        twist = np.stack((v, np.zeros_like(v), turn), axis=-1)
        return Forecast(integrate(twist), twist)


def condition(h: window.History, *, fixed=False):
    g, b = identify(h, fixed=fixed)
    n = len(h.actions)
    carry = b.weight @ g.carry
    coef = ((b.weight * b.gain) @ g.drive.reshape(len(g.delay), -1)).reshape(
        n, 2, HORIZON, -1
    )
    initial = modes(h.motion[:, -1].astype(float))
    u = h.actions[:, -PENDING:].transpose(0, 2, 1)
    known = carry * initial[..., None] + (coef[..., :PENDING] @ u[..., None])[..., 0]
    return State(h, known, coef[..., PENDING:], b.stats)
