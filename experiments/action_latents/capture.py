"""Record pre-decision observations, then roll seven identical-state alternatives.

No policy, fitted model or future annotation is used to generate a scene.
All times are in the simulation clock. A first strike above 1 N is recorded
even if it is gone at the next 20 ms encoder tick.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
import numpy as np

from contact_study import replay, scenarios
from rover_dynamics.observations import observed
from rover_dynamics.snapshot import WHEEL_BODIES
from terrain_forecast import fork, sensor

from .render import FRAMES, HEIGHT, SMALL, WIDTH, Surface

SEED = 509231
COUNTS = dict(
    fit=6144, dev=1024, calibration=3072, test=2048, geometry=1024, lag_grip=1024
)
# Shapes are per start, never per image. The full past covers t = -2 s through t = 0.
OBS = {
    "video": ("u1", (4, HEIGHT, WIDTH, 3)),
    "disparity": ("<u2", sensor.SHAPE),
    "past": ("<f4", (20, 2)),
    "gyro": ("<f4", (20,)),
    "encoder": ("<f4", (20, 6)),
    "plans": ("<f4", (7, 20, 2)),
}
LABELS = {
    "path": ("<f4", (7, 20, 3)),
    "slip": ("<f4", (7, 20)),
    "tilt": ("<f4", (7, 20)),
    "first_ms": ("<u2", (7,)),
    "peak": ("<f4", (7,)),
    "future": ("u1", (7, 4, *SMALL, 3)),
    "future_rates": ("<f4", (7, 4, 7)),
}


@dataclass(frozen=True)
class Example:
    observation: dict[str, np.ndarray]
    outcomes: dict[str, np.ndarray]

    def check(self):
        for data, spec in ((self.observation, OBS), (self.outcomes, LABELS)):
            if set(data) != set(spec):
                raise ValueError("scene keys")
            for k, (typ, shape) in spec.items():
                a = data[k]
                if (
                    a.dtype != np.dtype(typ)
                    or a.shape != shape
                    or not np.isfinite(a).all()
                ):
                    raise ValueError("scene field " + k)
        t = self.outcomes["first_ms"]
        if np.any((t != 65535) & ((t % 2 != 0) | (t > 2000))):
            raise ValueError("impact clock")
        return self


def history(case, surface):
    import mujoco as mj
    from rover_dynamics.run import Rig, Motor

    rig = Rig(case.variants[1], Motor(**case.motor))
    states, frames = [], []
    past = case.past.repeat(5, 0)
    for step, (left, right) in enumerate(past, 1):
        states.append(rig.tick(float(left), float(right)))
        if step in FRAMES:
            frames.append(surface.render(rig, case.sensor))
    obs = observed(
        past[None],
        np.array([s.rates for s in states])[None],
        np.array([s.twist[2] for s in states])[None],
    )
    stereo = sensor.capture(rig, case.image_seed, case.sensor)
    spec = mj.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mj.mj_stateSize(rig.model, spec))
    mj.mj_getState(rig.model, rig.data, state, spec)
    snap = fork.Snapshot(obs, stereo, state)
    inputs = dict(
        video=np.stack(frames),
        disparity=stereo,
        past=case.past.copy(),
        gyro=obs.gyro[0].astype("<f4"),
        encoder=obs.encoder[0].astype("<f4"),
        plans=case.plans.copy(),
    )
    return rig, snap, inputs


def rolling_error(pose, wheels, radius):
    """Signed encoder travel less body-forward travel, cumulative metres.

    This includes scrubbing, suspension motion and wheel lift. This observable
    proxy is not a tire/soil slip ratio. Use wheel hinge coordinates, never
    commanded speed. Yaw at the interval midpoint follows the shorter arc.
    """
    turn = np.diff(pose[..., 2], axis=1)
    yaw = pose[:, :-1, 2] + 0.5 * np.arctan2(np.sin(turn), np.cos(turn))
    delta = np.diff(pose[..., :2], axis=1)
    forward = delta[..., 0] * np.cos(yaw) + delta[..., 1] * np.sin(yaw)
    travel = radius * np.diff(wheels, axis=1).mean(axis=2)
    return (travel - forward).cumsum(axis=1)


def after(rig, case, surface, trace):
    import mujoco as mj

    times = 20 * np.arange(100)[:, None] + 2 * np.arange(replay.PER_TICK)[None, :]
    first = np.where(trace.force > replay.THRESHOLD_N, times[None], 65535).min((1, 2))
    j = [rig.model.joint(w).qposadr[0] for w in WHEEL_BODIES]
    wheels = trace.qpos[..., j]
    pose = trace.pose
    error = rolling_error(pose, wheels, rig.radius)
    # Future camera and rate measurements are training targets only. A separate
    # MjData prevents even a rendering query from mutating the original snapshot.
    future = np.empty((7, 4, *SMALL, 3), dtype="u1")
    clone = SimpleNamespace(model=rig.model, data=mj.MjData(rig.model), scene=rig.scene)
    for i, result in enumerate(trace.qpos):
        for k, step in enumerate(FRAMES):
            clone.data.qpos[:] = result[step]
            mj.mj_forward(clone.model, clone.data)
            future[i, k] = surface.render(clone, case.sensor, small=True)
    turns = np.diff(pose[..., 2], axis=1)
    speed = np.concatenate(
        (np.diff(wheels, axis=1), np.arctan2(np.sin(turns), np.cos(turns))[..., None]),
        axis=2,
    )
    return dict(
        path=trace.path().astype("<f4"),
        slip=error[:, 4::5].astype("<f4"),
        tilt=trace.tilt()[:, 1:].reshape(7, 20, 5).max(-1).astype("<f4"),
        first_ms=first.astype("<u2"),
        peak=trace.force.max((1, 2)).astype("<f4"),
        future=future,
        # Independent 100 ms averages ending at 0.5, 1, 1.5 and 2 seconds.
        future_rates=(speed.reshape(7, 20, 5, 7).sum(2)[:, 4::5] / 0.1).astype("<f4"),
    )


def generate(part, index, *, native=True):
    if part not in COUNTS or type(index) is not int or not 0 <= index < COUNTS[part]:
        raise ValueError("unknown scene")
    case = scenarios.scenario(SEED, part, index)
    surface = Surface.draw(case.image_seed)
    rig, snap, inputs = history(case, surface)
    trace = replay.roll(rig, snap, case.plans, native=native)
    return Example(inputs, after(rig, case, surface, trace)).check()
