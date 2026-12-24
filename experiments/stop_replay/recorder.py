"""Capture the strongest non-tire contact in each solve, including the endpoint."""

from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import dataclass
import math
import mujoco as mj
import numpy as np

from rover_dynamics.run import PERIOD_MS, Rig, Trace
from rover_dynamics.episodes import HISTORY
from rover_replay.drive import GROUP
from rover_replay.records import digest, natural
from contact_study.replay import THRESHOLD_N


@dataclass(frozen=True)
class Samples:
    step_ms: int
    peak: np.ndarray
    ids: np.ndarray
    xyz: np.ndarray

    @property
    def times(self):
        # mj_step's force is from the solve at the beginning of its step.
        # Every 20 ms also has a fresh forward solve, at the endpoint.
        return (
            np.arange(len(self.peak))[:, None] * PERIOD_MS
            + np.arange(self.peak.shape[1]) * self.step_ms
        )

    def describe(self, model):
        indices = np.argwhere(self.peak > THRESHOLD_N)
        active = np.flatnonzero(self.peak[:, -1] > THRESHOLD_N)
        i, j = np.unravel_index(self.peak.argmax(), self.peak.shape)
        k = int(self.ids[i, j])
        times = self.times
        return dict(
            first_ms=int(times[tuple(indices[0])]) if len(indices) else None,
            observed_ms=(int(active[0]) + 1) * PERIOD_MS if len(active) else None,
            peak_n=float(self.peak[i, j]),
            peak_ms=int(times[i, j]) if k >= 0 else None,
            geometry=(model.geom(k).name or model.body(model.geom_bodyid[k]).name)
            if k >= 0
            else None,
            point_m=self.xyz[i, j].tolist() if k >= 0 else None,
            fine_ticks=int((self.peak > THRESHOLD_N).any(1).sum()),
            sampled_ticks=int(len(active)),
        )


@dataclass(frozen=True)
class Recording:
    trace: Trace
    contact: Samples
    servo: np.ndarray

    @property
    def key(self):
        return digest(self.trace.qpos.tobytes() + self.contact.peak.tobytes())


class Recorder(Rig):
    """MuJoCo state and delayed command history can be branched together."""

    def __init__(self, scene, motor):
        super().__init__(scene, motor)
        self.steps = PERIOD_MS // scene.step_ms
        self.mask = np.ones(self.model.ngeom, bool)
        self.mask[list(self.tires)] = False
        self.force = np.zeros(6)

    def reset(self):
        super().reset()
        for _ in range(HISTORY):
            super().tick(0.0, 0.0)
        if self.state.belly:
            raise RuntimeError("unexpected stationary contact")

        return self.state

    def observe(self):
        self.state = super().observe()
        return self.state

    def fork(self):
        # MjData's copy constructor preserves warm start and points at the
        # same immutable model. No solve may be inserted at the branch.
        other = copy(self)
        other.data = copy(self.data)
        other.state = deepcopy(self.state)
        other.u = self.u.copy()
        other.delays = [q.copy() for q in self.delays]
        other.force = np.zeros(6)
        return other

    def contacts(self, samples, i, j):
        m, d = self.model, self.data
        pairs = d.contact.geom
        valid = self.mask[pairs]
        for k in np.flatnonzero(valid[:, 0] & valid[:, 1]):
            mj.mj_contactForce(m, d, k, self.force)
            normal = self.force[0]
            if not math.isfinite(normal):
                raise RuntimeError("nonfinite normal")
            if normal > samples.peak[i, j]:
                a, b = pairs[k]
                samples.peak[i, j] = normal
                samples.ids[i, j] = a if m.geom_bodyid[a] else b
                samples.xyz[i, j] = d.contact[k].pos

    def simulate(self, requests):
        commands = np.array(requests, dtype=float, copy=True)
        if (
            commands.ndim != 2
            or commands.shape[1] != 2
            or not 1 <= len(commands) <= 5000
            or not np.isfinite(commands).all()
            or np.max(abs(commands)) > 1.2
        ):
            raise ValueError("simulated commands")
        shape = len(commands), self.steps + 1
        samples = Samples(
            self.scene.step_ms,
            np.zeros(shape),
            np.full(shape, -1, np.int32),
            np.zeros((*shape, 3)),
        )
        servo = np.empty_like(commands)
        states = [self.state]
        for i, demand in enumerate(commands):
            for side, target in enumerate(demand):
                q = self.delays[side]
                q.append(float(target))
                self.u[side] += self.alpha[side] * (q.popleft() - self.u[side])
            servo[i] = self.u
            for j, g in enumerate(GROUP):
                self.data.ctrl[j] = self.u[g // 2] * self.motor.gain[g] / self.radius
            for s in range(self.steps):
                mj.mj_step(self.model, self.data)
                self.contacts(samples, i, s)
            self.observe()
            self.contacts(samples, i, self.steps)
            if self.state.belly != (samples.peak[i, -1] > THRESHOLD_N):
                raise RuntimeError("endpoint force disagrees")
            states.append(self.state)
        return Recording(Trace.stack(commands, states), samples, servo)


def replay(case, cut_ms):
    tick, rem = divmod(natural(cut_ms, 0, len(case.commands) * PERIOD_MS), PERIOD_MS)
    if rem:
        raise ValueError("unaligned change")
    rig = Recorder(case.scene, case.motor)
    commands = case.commands.copy()
    commands[tick:] = 0.0
    return rig.model, rig.simulate(commands)


def describe(model, log, goal, cut_ms):
    z = log.trace
    i = cut_ms // PERIOD_MS
    xy = z.pose[i:, :2]
    return dict(
        cut_ms=cut_ms,
        trajectory=log.key,
        **log.contact.describe(model),
        end_error_m=float(np.linalg.norm(z.pose[-1, :2] - goal[:2])),
        remaining_m=float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()),
        min_forward_m_s=float(z.twist[i:, 0].min()),
        min_lateral_m_s=float(z.twist[i:, 1].min()),
        final_speed_m_s=float(np.linalg.norm(z.twist[-10:, :2], axis=1).max()),
    )
