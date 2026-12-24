"""A transparent 20 ms simulated tick with an extra trace of solver contacts."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from rover_dynamics.run import Rig, PERIOD_MS
from rover_replay.drive import GROUP
from .replay import PER_TICK, STEPS, THRESHOLD_N


@dataclass(frozen=True)
class Impact:
    peak: np.ndarray
    part: np.ndarray

    @property
    def fine(self):
        return self.peak > THRESHOLD_N

    @property
    def times(self):
        return PERIOD_MS * np.arange(len(self.peak))[:, None] + 2 * np.arange(PER_TICK)

    @property
    def endpoint(self):
        return self.fine[:, -1]

    def summary(self, model):
        import mujoco as mj

        hit = self.fine
        if not len(hit):
            raise ValueError("empty impact trace")
        sampled = self.endpoint
        first = int(self.times[hit].min()) if hit.any() else None
        logged = int((sampled.argmax() + 1) * PERIOD_MS) if sampled.any() else None
        peak = None
        if first is not None:
            k = int(self.part.ravel()[self.peak.argmax()])
            peak = mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, k)
            if not peak:
                raise ValueError("unnamed impact geometry")
        return dict(
            first_ms=first,
            observed_ms=logged,
            peak_n=float(self.peak.max()),
            geometry=peak,
            fine_ticks=int(hit.any(1).sum()),
            sampled_ticks=int(sampled.sum()),
        )


class Inspector(Rig):
    """Match Rig.tick including the endpoint forward solve and delay queues."""

    def __init__(self, scene, motor):
        super().__init__(scene, motor)
        if (
            self.scene.step_ms != 2
            or self.model.opt.timestep != 0.002
            or self.model.nq != 17
            or self.model.nu != 7
            or PERIOD_MS != STEPS * 2
        ):
            raise ValueError("unsupported simulator timing or mechanism")
        self._non_tire = np.ones(self.model.ngeom, bool)
        self._non_tire[list(self.tires)] = False
        self._vector = np.empty(6)

    def reset(self):
        self._peaks = []
        self._parts = []
        return super().reset()

    def _record(self, forces, parts, index):
        import mujoco as mj

        m, d = self.model, self.data
        ids = d.contact.geom
        present = self._non_tire[ids]
        for k in np.flatnonzero(present[:, 0] & present[:, 1]):
            mj.mj_contactForce(m, d, k, self._vector)
            v = self._vector[0]
            if not math.isfinite(v):
                raise RuntimeError("non-finite simulated force")
            if v > forces[index]:
                a, b = ids[k]
                forces[index] = v
                parts[index] = a if m.geom_bodyid[a] else b

    def tick(self, left, right):
        import mujoco as mj

        if (
            not math.isfinite(left)
            or not math.isfinite(right)
            or max(abs(left), abs(right)) > 1.2
        ):
            raise ValueError("simulated side request")
        for i, u in enumerate((float(left), float(right))):
            self.delays[i].append(u)
            self.u[i] += self.alpha[i] * (self.delays[i].popleft() - self.u[i])
        for j, g in enumerate(GROUP):
            self.data.ctrl[j] = self.u[g // 2] * self.motor.gain[g] / self.radius
        force = np.zeros(PER_TICK)
        part = np.full(PER_TICK, -1, np.int32)
        for s in range(STEPS):
            mj.mj_step(self.model, self.data)
            self._record(force, part, s)
        state = self.observe()
        self._record(force, part, STEPS)
        if state.belly != (force[-1] > THRESHOLD_N):
            raise RuntimeError("mismatched observed contact")
        self._peaks.append(force)
        self._parts.append(part)
        return state

    def prefix(self, ticks):
        """Advance a stationary history exactly as in the closed-loop trial."""
        if type(ticks) is not int or not 1 <= ticks <= 10000 or self._peaks:
            raise ValueError("stationary history length or order")
        for _ in range(ticks):
            state = super().tick(0.0, 0.0)
        if self._peaks or self._parts or state.belly:
            raise ValueError("expected an initial stationary history")
        return state

    def contacts(self):
        if not self._peaks:
            raise ValueError("no commands in this trace")
        return Impact(np.stack(self._peaks), np.stack(self._parts))
