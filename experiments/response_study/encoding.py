"""Shared observation encoding and exact reflection action for the two sides."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from rover_dynamics.observations import History, RADIUS, check
from . import estimate

KINDS = ("direct", "hybrid")
HISTORY_WIDTH = 9
STATS_WIDTH = 15
FUTURE_WIDTH = 9
HEAD_WIDTH = 5


def noisy(h, seed):
    h.validate()
    rng = np.random.default_rng(seed)

    def error(shape, scale, offset):
        return (
            scale * rng.standard_normal(shape)
            + offset * rng.standard_normal((shape[0], 1, *shape[2:]))
        ).astype("f4")

    result = History(
        h.actions,
        h.encoder + error(h.encoder.shape, 0.04, 0.012),
        h.gyro + error(h.gyro.shape, 0.01, 0.003),
    )
    result.validate()
    return result


def state(h, kind):
    if kind not in KINDS:
        raise ValueError("response model kind")
    h.validate()
    observations = np.concatenate(
        (h.actions, h.encoder * RADIUS, h.gyro[..., None]), axis=-1, dtype=np.float32
    )
    stats = np.zeros((len(observations), STATS_WIDTH), "f4")
    context = None
    if kind == "hybrid":
        context = estimate.condition(h)
        delta = context.stats - np.array([0.08, 0.04, 0.14, 0.06, 1.0, 0.02, 0.02])
        normalized = delta * np.array([10.0, 15.0, 6.0, 10.0, 10.0, 20.0, 10.0])
        stats[:, :14] = np.clip(normalized, -5.0, 5.0).reshape(len(stats), 14)
        stats[:, 14] = (context.turn[:, 0] - 0.63) * 5.0
    return observations, stats, context


def proposed(plan, context):
    if plan.ndim != 3 or not 1 <= len(plan) <= 4096 or not 1 <= plan.shape[1] <= 30:
        raise ValueError("response action shape")
    check("plan", plan, (*plan.shape[:2], 2), 1.200001)
    x = np.zeros((*plan.shape[:2], FUTURE_WIDTH), "f4")
    y = np.zeros((*plan.shape[:2], 6), "f4")
    x[:, :, :2] = plan
    if context is not None:
        p = context.predict(plan)
        x[:, :, 2:4] = p.end
        x[:, :, 4:6] = p.mean
        x[:, :, 6:] = p.twist
        y[:, :, :2] = p.end
        y[:, :, 2] = (p.end[:, :, 1] - p.end[:, :, 0]) * context.turn
        y[:, :, 3:] = p.twist
    return x, y


def reflect_history(obs):
    return np.concatenate((obs[:, :, [1, 0, 5, 6, 7, 2, 3, 4]], -obs[:, :, 8:]), axis=2)


def reflect_metadata(stats):
    return np.concatenate((stats[:, 7:14], stats[:, :7], stats[:, 14:]), axis=1)


def reflect_plan(x):
    return np.concatenate((x[:, :, [1, 0, 3, 2, 5, 4, 6]], -x[:, :, 7:]), axis=2)


def activity(observations, plan):
    """Attenuate learned corrections near an unexcited stationary state.

    Include two pending controls plus the latest measured rates. Decay
    activation after a stop, without requiring a future command.
    """
    initial = np.maximum(
        np.abs(observations[:, -2:, :2]).max(axis=(1, 2)),
        np.abs(observations[:, -1, 2:]).max(axis=1),
    )
    decay = 0.8 ** np.arange(1, plan.shape[1] + 1)
    requested = np.abs(plan[:, :, :2]).max(-1)
    envelope = (
        np.maximum.accumulate(np.maximum(initial[:, None], requested / decay), axis=1)
        * decay
    )
    return (-np.expm1(-np.square(envelope / 0.025))).astype("f4")[..., None]


def scales(kind):
    if kind not in KINDS:
        raise ValueError("response kind")
    return np.array(
        [0.20, 0.20, 0.35, 0.18, 0.055, 0.35]
        if kind == "hybrid"
        else [0.80, 0.80, 0.95, 0.8, 0.08, 0.95],
        np.float32,
    )


@dataclass(frozen=True)
class Features:
    observations: np.ndarray
    stats: np.ndarray
    future: np.ndarray
    base: np.ndarray


def encode(query, kind, *, batch=128):
    query.validate()
    if type(batch) is not int or not 1 <= batch <= 512:
        raise ValueError("response batch size")
    rows = []
    for i in range(0, len(query.plan), batch):
        q = query.take(slice(i, i + batch))
        h, z, c = state(q.history, kind)
        x, b = proposed(q.plan, c)
        rows.append((h, z, x, b))
    return Features(*(np.concatenate(col) for col in zip(*rows)))
