"""Simulated, tick-aligned actuator commands, encoders and independent pose."""

from __future__ import annotations

from collections import deque
import csv
from dataclasses import dataclass
import io
import math

import mujoco as mj
import numpy as np

from rover_replay.drive import GROUP
from rover_replay.identification import COLUMNS
from rover_replay.records import finite

from .scene import Scene, compile_scene
from .snapshot import WHEEL_BODIES, read

SUSPENSION = ("rocker_left", "bogie_left", "rocker_right", "bogie_right")
PERIOD_MS = 20


@dataclass(frozen=True)
class Motor:
    """Four group setpoints. The lag is upstream of the torque-limited servo."""

    delay: tuple[int, int] = (2, 2)
    response_s: tuple[float, float] = (0.080, 0.085)
    gain: tuple[float, float, float, float] = (1, 1, 1, 1)

    def __post_init__(self):
        if (
            len(self.delay) != 2
            or len(self.response_s) != 2
            or len(self.gain) != 4
            or not finite(*self.response_s, *self.gain)
            or any(type(d) is not int or not 0 <= d <= 10 for d in self.delay)
            or min(self.response_s) < 0.005
            or max(self.response_s) > 0.5
            or min(self.gain) < 0.65
            or max(self.gain) > 1.3
        ):
            raise ValueError("motor fixture")


@dataclass(frozen=True)
class State:
    qpos: np.ndarray
    pose: np.ndarray
    twist: np.ndarray
    rates: np.ndarray
    suspension: np.ndarray
    normal: np.ndarray
    torque: np.ndarray
    tilt: float
    belly: bool


@dataclass(frozen=True)
class Trace:
    """State arrays start at rest and end after the last command."""

    commands: np.ndarray
    qpos: np.ndarray
    pose: np.ndarray
    twist: np.ndarray
    rates: np.ndarray
    suspension: np.ndarray
    normal: np.ndarray
    torque: np.ndarray
    tilt: np.ndarray
    belly: np.ndarray

    @classmethod
    def stack(cls, requests, states):
        if len(requests) + 1 != len(states):
            raise ValueError("missing state")
        arrays = {
            key: np.array([getattr(s, key) for s in states])
            for key in State.__annotations__
        }
        arrays["pose"][:, 2] = np.unwrap(arrays["pose"][:, 2])
        return cls(np.array(requests, dtype=float), **arrays)

    def as_csv(self):
        """Match the end-of-tick velocity-only identification format."""
        buf = io.StringIO()
        out = csv.writer(buf, lineterminator="\n")
        out.writerow(COLUMNS)
        for i, u in enumerate(self.commands):
            end = i + 1
            out.writerow(
                [
                    PERIOD_MS * i,
                    *u,
                    *self.rates[end],
                    self.twist[end, 0],
                    self.twist[end, 2],
                ]
            )
        return buf.getvalue().encode()

    def summary(self):
        return dict(
            ticks=len(self.commands),
            seconds=len(self.commands) * PERIOD_MS / 1000,
            end=(self.pose[-1] - self.pose[0]).tolist(),
            low_load_fraction=float(np.mean(np.min(self.normal, axis=1) < 1)),
            min_supported=int(np.min((self.normal >= 1).sum(1))),
            peak_axle_nm=float(np.max(np.abs(self.torque))),
            peak_tilt_deg=float(np.degrees(self.tilt.max())),
            peak_linkage_deg=float(
                np.degrees(
                    np.max(np.abs(self.suspension[:, 0] + self.suspension[:, 2]))
                )
            ),
            body_contact_samples=int(self.belly.sum()),
        )


def planar(q, v):
    """Project the free joint onto horizontal axes tied to its forward vector."""
    rot = np.empty(9)
    mj.mju_quat2Mat(rot, q[3:7])
    R = rot.reshape(3, 3)
    x, y = R[:2, 0]
    norm_sq = x * x + y * y
    if norm_sq < 0.05 or R[2, 2] < 0:
        raise ValueError("outside planar attitude domain")
    yaw = math.atan2(y, x)
    # The first three free-joint rates are world linear velocities. The
    # remaining three are local angular rates. Differentiate R * e_x.
    dx, dy = R[:2, 1] * v[5] - R[:2, 2] * v[4]
    norm = math.sqrt(norm_sq)
    body = np.array(
        [
            (x * v[0] + y * v[1]) / norm,
            (x * v[1] - y * v[0]) / norm,
            (x * dy - y * dx) / norm_sq,
        ]
    )
    tilt = math.acos(min(1, max(-1, R[2, 2])))
    return np.array([q[0], q[1], yaw]), body, tilt


class Rig:
    """No hardware endpoint. One independent simulator state per instance."""

    def __init__(self, scene=Scene(), motor=Motor()):
        self.scene = scene
        self.motor = motor
        self.model = compile_scene(scene)
        self.data = mj.MjData(self.model)
        self.radius = read()["wheel"]["radius"]
        self.wheels = [self.model.joint(w).dofadr[0] for w in WHEEL_BODIES]
        self.hinges = [self.model.joint(w).qposadr[0] for w in SUSPENSION]
        self.tires = {
            self.model.geom("tire_" + w).id: i for i, w in enumerate(WHEEL_BODIES)
        }
        self.alpha = tuple(
            -math.expm1(-PERIOD_MS / (1000 * v)) for v in motor.response_s
        )
        self.reset()

    def reset(self):
        self.delays = [deque([0.0] * d) for d in self.motor.delay]
        self.u = [0.0, 0.0]
        mj.mj_resetData(self.model, self.data)
        mj.mj_step(self.model, self.data, nstep=1200 // self.scene.step_ms)
        state = self.observe()
        if (
            self.data.time < 1.19
            or state.belly
            or np.min(state.normal) < 1.0
            or np.max(abs(self.data.qvel)) > 0.005
        ):
            raise RuntimeError("invalid settling conditions")
        return state

    def observe(self):
        m, d = self.model, self.data
        # mj_step integrates qpos at the end. Recompute contact at the *new*
        # coordinates so that the logged forces share a timestamp with pose.
        mj.mj_forward(m, d)
        if (
            d.warning.number.any()
            or not np.isfinite(d.qpos).all()
            or not np.isfinite(d.qvel).all()
        ):
            raise RuntimeError("simulator integration warning")
        pose, twist, tilt = planar(d.qpos, d.qvel)
        forces = np.zeros(6)
        force = np.empty(6)
        belly = False
        for k in range(d.ncon):
            a, b = d.contact[k].geom
            idx = self.tires.get(a, self.tires.get(b))
            mj.mj_contactForce(m, d, k, force)
            if idx is None:
                belly |= bool(force[0] > 1)
            else:
                forces[idx] += force[0]
        return State(
            d.qpos.copy(),
            pose,
            twist,
            d.qvel[self.wheels],
            d.qpos[self.hinges],
            forces,
            d.actuator_force[:6].copy(),
            tilt,
            belly,
        )

    def tick(self, left, right):
        if not finite(left, right) or max(abs(left), abs(right)) > 1.2:
            raise ValueError("invalid simulated side demand")
        for i, requested in enumerate((left, right)):
            self.delays[i].append(requested)
            self.u[i] += self.alpha[i] * (self.delays[i].popleft() - self.u[i])
        for j, group in enumerate(GROUP):
            self.data.ctrl[j] = (
                self.u[group // 2] * self.motor.gain[group] / self.radius
            )
        mj.mj_step(self.model, self.data, nstep=PERIOD_MS // self.scene.step_ms)
        return self.observe()

    def run(self, commands):
        seq = np.asarray(commands)
        if (
            seq.ndim != 2
            or seq.shape[1] != 2
            or not 1 <= len(seq) <= 100000
            or seq.dtype.kind not in "fiu"
            or not np.isfinite(seq).all()
            or np.max(np.abs(seq.astype(float))) > 1.2
        ):
            raise ValueError("drive sequence")
        states = [self.reset()]
        for left, right in seq:
            states.append(self.tick(float(left), float(right)))
        return Trace.stack(seq, states)
