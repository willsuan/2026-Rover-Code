"""Matched futures from one observation boundary and one wheel history.

Each group samples a vehicle and commands once. Only the terrain beyond the
immediate footprint changes. All three histories are checked for equality.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from rover_dynamics.episodes import draw
from rover_dynamics.observations import History, observed, relative
from rover_dynamics.scene import Patch, Scene
from rover_replay.records import natural

from .sensor import Noise, capture

SPLITS = {
    "fit": 1201,
    "dev": 1207,
    "test": 1213,
    "high": 1217,
    "degraded": 1223,
    "ranking": 1229,
    "combined": 1231,
}
BRANCHES = ("level", "left", "right")
STEERING = (-0.32, -0.21, -0.105, 0.0, 0.105, 0.21, 0.32)


@dataclass(frozen=True)
class Trial:
    scene: Scene
    motor: dict
    past: np.ndarray
    plans: np.ndarray
    variants: tuple[Scene, ...]
    sensor: Noise
    image_seed: int


def generate(seed, split, index):
    natural(seed, 0, 2**32 - 1)
    natural(index, 0, 2**32 - 1)
    if split not in SPLITS:
        raise ValueError("terrain partition")
    stem = np.random.SeedSequence([seed, SPLITS[split], index])
    vehicle, route, patch, camera = map(np.random.default_rng, stem.spawn(4))
    sim = draw(int(vehicle.integers(2**32)), "fit", index)
    scene = replace(sim.scene, patches=())
    sensor = Noise(
        sigma_px=camera.uniform(0.075, 0.24),
        missing=camera.uniform(0.03, 0.18),
        speckle=camera.uniform(0.0001, 0.004),
        yaw=camera.normal(0, 0.004),
        roll=camera.normal(0, 0.004),
        pitch=camera.normal(0, 0.005),
        horizontal_m=camera.uniform(-0.007, 0.007),
        vertical_m=camera.uniform(-0.007, 0.007),
        disparity_bias=camera.uniform(-0.06, 0.06),
    )
    if split in ("degraded", "combined"):
        sensor = replace(
            sensor,
            sigma_px=camera.uniform(0.36, 0.85),
            missing=camera.uniform(0.33, 0.65),
            speckle=0.012,
            pitch=camera.uniform(-0.028, 0.028),
            disparity_bias=camera.uniform(-0.27, 0.27),
        )
    # Keep prior motion small enough to exclude every obstacle from any
    # contact during identification. Exact agreement is checked separately.
    past = np.zeros((20, 2), np.float32)
    if route.random() < 0.8:
        for k in range(0, 20, 5):
            v, turn = route.uniform(-0.09, 0.12), route.uniform(-0.23, 0.23)
            past[k : k + 5] = [v - turn, v + turn]
    width = patch.uniform(0.14, 0.335)
    length = patch.uniform(0.095, 0.255)
    y = patch.uniform(0.27, 0.69)
    start = patch.uniform(1.015, 1.55)
    height = (
        patch.uniform(0.093, 0.128)
        if split in ("high", "combined")
        else patch.uniform(0.024, 0.090)
    )
    mu = patch.uniform(0.28, 1.08)
    versions = [scene]
    for sign in (1, -1):
        obstacle = Patch(start + length, sign * y, height, length, width, mu)
        versions.append(replace(scene, patches=(obstacle,)))
    speeds = route.uniform(0.49, 0.87, 4).repeat(5)
    if split in ("ranking", "combined"):
        turns = np.array(
            [np.repeat([a, a * 0.65, -a * 0.35, -a * 0.45], 5) for a in STEERING]
        )
    else:
        turns = route.uniform(-0.31, 0.31, 4).repeat(5)[None]
        if route.random() < 0.18:
            turns.fill(0)
    plans = np.stack([speeds - turns, speeds + turns], axis=-1)
    plans /= np.maximum(1.0, np.max(abs(plans), axis=2, keepdims=True) / 0.95)
    return Trial(
        scene,
        sim.motor,
        past,
        plans.astype("<f4"),
        tuple(versions),
        sensor,
        int(camera.integers(2**32)),
    )


@dataclass(frozen=True)
class Snapshot:
    history: History
    observation: np.ndarray
    state: np.ndarray


def start(trial, branch):
    import mujoco as mj
    from rover_dynamics.run import Rig, Motor

    natural(branch, 0, len(BRANCHES) - 1)
    rig = Rig(trial.variants[branch], Motor(**trial.motor))
    past = trial.past.repeat(5, 0)
    states = [rig.tick(float(lft), float(rgt)) for lft, rgt in past]
    history = observed(
        past[None],
        np.array([s.rates for s in states])[None],
        np.array([s.twist[2] for s in states])[None],
    )
    # Use the same noise realization on each side of each matched pair.
    image = capture(rig, trial.image_seed, trial.sensor)
    spec = mj.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mj.mj_stateSize(rig.model, spec))
    mj.mj_getState(rig.model, rig.data, state, spec)
    return rig, Snapshot(history, image, state)


def execute(trial, branch):
    """Branch an exact physics checkpoint and the pending actuator queues."""
    from collections import deque
    import mujoco as mj
    from rover_dynamics.run import Trace

    rig, snap = start(trial, branch)
    delay = [tuple(q) for q in rig.delays]
    speed = tuple(rig.u)
    results = []
    for segment in trial.plans:
        mj.mj_setState(rig.model, rig.data, snap.state, mj.mjtState.mjSTATE_INTEGRATION)
        rig.delays = [deque(q) for q in delay]
        rig.u = list(speed)
        sequence = segment.repeat(5, axis=0)
        frames = [rig.observe()]
        for left, right in sequence:
            frames.append(rig.tick(float(left), float(right)))
        results.append(Trace.stack(sequence, frames))
    return snap, results


def labels(trace):
    path = relative(trace.pose[None, 5::5], trace.pose[None, 0])[0]

    def blocks(a):
        return a[1:].reshape(-1, 5)

    return dict(
        path=path,
        tilt=blocks(trace.tilt).max(1),
        touch=blocks(trace.belly).any(1),
        load=blocks(trace.normal.min(1)).min(1),
    )


def trial_arrays(trial):
    pairs = [execute(trial, i) for i in range(len(BRANCHES))]
    base = pairs[0][0]
    for snap, _ in pairs[1:]:
        # State layouts are identical. Extra static geoms cannot alter the
        # floating base or any wheel before first physical interaction.
        if not np.array_equal(base.state, snap.state) or any(
            not np.array_equal(getattr(base.history, key), getattr(snap.history, key))
            for key in History.__annotations__
        ):
            raise RuntimeError("future terrain influenced the past")
    targets = [[labels(t) for t in traces] for _, traces in pairs]
    return dict(
        past=trial.past,
        encoder=base.history.encoder[0].astype("<f4"),
        gyro=base.history.gyro[0].astype("<f4"),
        plans=trial.plans,
        disparity=np.stack([snap.observation for snap, _ in pairs]),
        **{
            key: np.array([[a[key] for a in group] for group in targets], dtype="<f4")
            for key in targets[0][0]
        },
    )
