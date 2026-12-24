"""Causal inputs shared by the motion predictor, training and CPU replay."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dataset import Query, SOURCES, STEPS
from .kinematics import Reference, fit, validate


@dataclass(frozen=True)
class Inputs:
    features: np.ndarray
    baseline: np.ndarray
    wheel: np.ndarray
    gate: np.ndarray
    scales: np.ndarray


def reflected(q):
    return Query(q.commands[..., ::-1], q.initial[..., ::-1])


@dataclass(frozen=True)
class Context:
    name: str
    nominal: Reference
    bounded: Reference
    speed: float
    turn: float

    @classmethod
    def fit(cls, data):
        poses = data.target
        speed = float(np.percentile(np.linalg.norm(poses[:, :2], axis=1), 90)) / 2
        turn = float(np.percentile(abs(poses[:, 2]), 90)) / 2
        return cls(
            data.name,
            fit(data, "polynomial"),
            fit(data, "bounded"),
            max(0.1, speed),
            max(0.1, turn),
        )

    def prepare(self, q: Query):
        validate(q)
        wheel_scale = self.nominal.scale
        u = q.commands / wheel_scale
        initial = np.broadcast_to(q.initial[:, None, :] / wheel_scale, u.shape)
        # Wheel rollouts depend on the initial measured pair and the plan only.
        response = self.bounded.actuator.predict(q)
        wheel = response / wheel_scale
        velocity = np.array([self.speed, self.speed, self.turn])
        prior = self.nominal.twist(q) / velocity
        alternative = self.bounded.project(response) / velocity
        domain = np.zeros((*u.shape[:2], len(SOURCES)))
        domain[..., tuple(SOURCES).index(self.name)] = 1.0
        time = np.broadcast_to(
            np.arange(STEPS)[None, :, None] / STEPS, (*u.shape[:2], 1)
        )
        active = np.maximum(np.max(abs(initial), axis=-1), np.max(abs(u), axis=-1))
        # The zero state with no command is an absorbing equilibrium.
        gate = np.minimum(1, 8 * np.maximum.accumulate(active, axis=1))
        features = np.concatenate(
            (
                u,
                initial,
                wheel,
                u - wheel,
                abs(u - wheel),
                prior,
                alternative,
                domain,
                time,
            ),
            axis=-1,
        )
        scales = np.broadcast_to(velocity, (len(u), 3))
        return Inputs(
            *(
                np.ascontiguousarray(a, dtype=np.float32)
                for a in (features, 0.5 * (prior + alternative), wheel, gate, scales)
            )
        )
