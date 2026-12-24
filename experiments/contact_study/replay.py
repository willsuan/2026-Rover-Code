"""Clone one solver snapshot and inspect every integration step of each plan."""

from __future__ import annotations
from dataclasses import dataclass

import numpy as np

from rover_replay.drive import GROUP
from rover_replay.records import natural
from rover_dynamics.observations import relative

STEPS = 10
PER_TICK = STEPS + 1
THRESHOLD_N = 1.0


@dataclass(frozen=True)
class Trace:
    qpos: np.ndarray
    force: np.ndarray
    part: np.ndarray

    @property
    def pose(self):
        # MuJoCo free-joint quaternions use w,x,y,z, in world coordinates.
        w, x, y, z = np.moveaxis(self.qpos[..., 3:7], -1, 0)
        yaw = np.arctan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))
        return np.concatenate((self.qpos[..., :2], yaw[..., None]), axis=-1)

    def path(self):
        a = self.pose
        return relative(a[:, 5::5], a[:, 0])

    def tilt(self):
        x, y = self.qpos[..., 4], self.qpos[..., 5]
        return np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1))

    def touch(self, *, endpoints_only=False):
        values = self.force[:, :, -1] if endpoints_only else self.force.max(axis=-1)
        return values > THRESHOLD_N


def servos(rig, plans):
    """Same two filtered side speeds and four gains as the tick reference."""
    if (
        not isinstance(plans, np.ndarray)
        or plans.ndim != 3
        or plans.shape[-1] != 2
        or not 1 <= plans.shape[0] <= 256
        or not 1 <= plans.shape[1] <= 40
        or plans.dtype.kind != "f"
        or not np.isfinite(plans).all()
        or np.max(abs(plans)) > 1.2
    ):
        raise ValueError("servo plan")
    active = plans.astype(float).repeat(5, axis=1)
    n, h, _ = active.shape
    u = np.broadcast_to(rig.u, (n, 2)).astype(float)
    alpha = np.asarray(rig.alpha)
    for j in range(2):
        pending = np.asarray(rig.delays[j], float)
        if len(pending) != rig.motor.delay[j]:
            raise ValueError("queued samples")
        if len(pending):
            active[:, :, j] = np.concatenate(
                (np.broadcast_to(pending, (n, len(pending))), active[:, :, j]), axis=1
            )[:, :h]
    speeds = np.empty_like(active)
    for k in range(h):
        u += alpha * (active[:, k] - u)
        speeds[:, k] = u
    gain = np.asarray(rig.motor.gain)[np.asarray(GROUP)]
    value = speeds[:, :, np.asarray(GROUP) // 2] * gain / rig.radius
    return np.ascontiguousarray(value, dtype=np.float64)


def validate(rig, state, controls):
    import mujoco as mj

    size = mj.mj_stateSize(rig.model, mj.mjtState.mjSTATE_INTEGRATION)
    if (
        not isinstance(state, np.ndarray)
        or state.dtype != np.float64
        or state.shape != (size,)
        or not state.flags.c_contiguous
        or not np.isfinite(state).all()
        or controls.dtype != np.float64
        or controls.ndim != 3
        or controls.shape[-1] != 6
        or not np.isfinite(controls).all()
        or abs(controls).max() > 15
        or rig.model.opt.timestep != 0.002
        or rig.model.nq != 17
    ):
        raise ValueError("solver inputs")


def reference(rig, state, controls):
    """Transparent scalar implementation using the Python bindings."""
    import mujoco as mj

    validate(rig, state, controls)
    model = rig.model
    n, t, _ = controls.shape
    qpos = np.empty((n, t + 1, model.nq))
    forces = np.zeros((n, t, PER_TICK))
    part = np.full((n, t, PER_TICK), -1, np.int32)
    vector = np.empty(6)
    for i, sequence in enumerate(controls):
        data = mj.MjData(model)
        mj.mj_setState(model, data, state, mj.mjtState.mjSTATE_INTEGRATION)
        mj.mj_forward(model, data)
        qpos[i, 0] = data.qpos
        for j, request in enumerate(sequence):
            data.ctrl[:6] = request
            for s in range(PER_TICK):
                if s < STEPS:
                    mj.mj_step(model, data)
                else:
                    mj.mj_forward(model, data)
                for k in range(data.ncon):
                    a, b = data.contact[k].geom
                    if a in rig.tires or b in rig.tires:
                        continue
                    mj.mj_contactForce(model, data, k, vector)
                    if not np.isfinite(vector[0]):
                        raise RuntimeError("contact force")
                    if vector[0] > forces[i, j, s]:
                        forces[i, j, s] = vector[0]
                        part[i, j, s] = a if model.geom_bodyid[a] else b
            qpos[i, j + 1] = data.qpos
        if np.any(data.warning.number):
            raise RuntimeError("simulation warning")
    return qpos, forces, part


def roll(rig, snapshot, plans, *, native=True, workers=1):
    """Offline only. Accept a snapshot and pending motor state from the same rig."""
    import mujoco as mj

    natural(workers, 1, 8)
    controls = servos(rig, plans)
    state = snapshot.state
    validate(rig, state, controls)
    current = np.empty_like(state)
    mj.mj_getState(rig.model, rig.data, current, mj.mjtState.mjSTATE_INTEGRATION)
    if not np.array_equal(state, current):
        raise ValueError("snapshot changed")
    if native:
        import _contact_sampling as core

        raw = core.simulate(rig.model, state, controls, workers)
    else:
        if workers != 1:
            raise ValueError("serial reference")
        raw = reference(rig, state, controls)
    trace = Trace(*raw)
    n, t = controls.shape[:2]
    if (
        trace.qpos.shape != (n, t + 1, 17)
        or trace.force.shape != (n, t, PER_TICK)
        or trace.part.shape != trace.force.shape
        or not np.isfinite(trace.qpos).all()
        or not np.isfinite(trace.force).all()
        or trace.force.min() < 0
        or np.any((trace.force > 0) != (trace.part >= 0))
        or np.any(trace.part >= rig.model.ngeom)
        or np.max(abs(np.linalg.norm(trace.qpos[:, :, 3:7], axis=2) - 1)) > 1e-7
    ):
        raise RuntimeError("contact solver result")
    return trace
