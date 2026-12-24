"""Body-velocity histories and a bank of causal responses to a proposed trajectory."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import numpy as np

from . import response as R, window as W

HISTORY = 14
STATS = 14
BASIS = 14
LAYERS = (1, 2, 4, 8)
WIDTH = 48
KINDS = ("recurrent", "linear", "dynamic")
SCALE = np.array([0.145, 0.04, 0.20], "f4")
SIGN = np.array([1.0, -1.0, -1.0], "f4")
SIGN.flags.writeable = False
SCALE.flags.writeable = False


def encode(history):
    u = history.actions
    v = history.motion
    means = R.modes(v)
    delta = np.diff(means, axis=1, prepend=means[:, :1])
    dy = np.diff(u, axis=1, prepend=u[:, :1])
    slip = u - means
    z = np.concatenate(
        (u, means, slip, dy, 3 * delta, abs(slip), 12 * v[..., 1:2], abs(v[..., 2:])),
        axis=-1,
    )
    return z.clip(-4.0, 4.0).astype("f4")


def mirror_history(z):
    return np.concatenate(
        (z[..., [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10]], -z[..., 12:13], z[..., 13:]),
        axis=-1,
    )


def mirror_plan(z):
    return z.reshape(*z.shape[:-1], BASIS // 2, 2)[..., ::-1].reshape(z.shape)


def stats(s):
    mean = np.array([0.09, 0.04, 0.19, 0.08, 0.96, 0.025, 0.04])
    scale = np.array([15, 25, 8, 12, 10, 20, 16])
    return ((s - mean) * scale).reshape(len(s), -1).clip(-5, 5).astype("f4")


def reflect_stats(q):
    return np.concatenate((q[..., 7:], q[..., :7]), axis=-1)


@lru_cache(maxsize=1)
def alternatives():
    return R.kernels(
        np.array([0.0, 0.04, 0.10, 0.16, 0.20]),
        np.array([0.055, 0.11, 0.205, 0.30, 0.415]),
    )


@dataclass(frozen=True)
class Proposal:
    basis: np.ndarray
    base: np.ndarray
    activity: np.ndarray


@dataclass(frozen=True)
class Context:
    history: np.ndarray
    stats: np.ndarray
    state: R.State
    carry: np.ndarray

    def offer(self, plan):
        W.check(plan, len(self.history))
        n, t = plan.shape[:2]
        known = self.state.means(plan)
        base = np.stack(
            (
                known.mean(axis=-1),
                np.zeros((n, t)),
                (known[..., 1] - known[..., 0]) / (2 * R.HALF_WIDTH),
            ),
            axis=-1,
        )
        w = alternatives()
        all_means = (
            self.carry[:, :, :t]
            + w.drive[None, :, :t, R.PENDING : R.PENDING + t] @ plan[:, None]
        )
        delta = all_means - known[:, None]
        basis = np.concatenate(
            (plan, known, delta.transpose(0, 2, 1, 3).reshape(n, t, -1)), axis=-1
        )
        # Causal excitation, with gradual decay at zero demand. Only the
        # preceding three inputs remain in the transport model.
        h = self.state.history
        origin = np.maximum(
            abs(h.actions[:, -3:]).max(axis=(1, 2)), abs(h.motion[:, -1]).max(axis=-1)
        )
        d = 0.78 ** np.arange(1, t + 1)
        active = d * np.maximum.accumulate(
            np.maximum(origin[:, None], abs(plan).max(-1) / d), axis=1
        )
        gate = -np.expm1(-np.square(active / 0.03))
        return Proposal(
            basis.astype("f4"), base.astype("f4"), gate[..., None].astype("f4")
        )


def condition(history: W.History):
    p = R.condition(history)
    g = alternatives()
    modes = R.modes(history.motion[:, -1].astype(float))
    carry = g.carry[None, :, :, None] * modes[:, None, None, :]
    carry += g.drive[None, :, :, : R.PENDING] @ history.actions[:, None, -R.PENDING :]
    return Context(encode(history), stats(p.stats), p, carry)
