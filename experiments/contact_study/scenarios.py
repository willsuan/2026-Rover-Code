"""Paired, multi-action scenes for estimating a non-tire contact veto.

One scene is one statistical unit. Paired interventions retain the same seven
proposed actions and camera noise draws for each underlying scene.
"""

from __future__ import annotations
from dataclasses import replace
import numpy as np

from rover_replay.records import natural
from rover_dynamics.episodes import draw
from rover_dynamics.scene import Patch
from terrain_forecast.fork import generate, start
from .replay import roll, THRESHOLD_N

BASE_SEED = 849023
PARTITIONS = {
    "fit": (8192, 4031),
    "dev": (1024, 4051),
    "calibration": (4096, 4073),
    "test": (2048, 4091),
    "lag_grip": (1024, 4091),
    "geometry": (1024, 4091),
}
ALTERNATE = ("test", "lag_grip", "geometry")


def scenario(seed, split, index):
    natural(seed, 0, 2**32 - 1)
    if split not in PARTITIONS:
        raise ValueError("unknown contact split")
    count, domain = PARTITIONS[split]
    natural(index, 0, count - 1)
    core, ground, extra = np.random.SeedSequence([seed, domain, index]).spawn(3)
    choices, rocks, other = map(np.random.default_rng, (core, ground, extra))
    # Optics quality is sampled independently of obstacle presence.
    family = "combined" if choices.random() < 0.35 else "ranking"
    trial = generate(int(choices.integers(2**32)), family, index)
    shifted = split == "lag_grip"
    plant = draw(
        int(choices.integers(2**32)), "compound" if shifted else "reference", index
    )
    base = replace(plant.scene, patches=())
    high = split == "geometry"
    side = int(rocks.choice((-1, 1)))
    present = rocks.random() < 0.84
    start_x = rocks.uniform(1.03, 1.62)
    width = rocks.uniform(0.105, 0.315)
    length = rocks.uniform(0.08, 0.24)
    mu = rocks.uniform(0.12, 0.225) if shifted else rocks.uniform(0.28, 1.08)
    y = side * rocks.uniform(0.21, 0.77)
    height = rocks.uniform(0.095, 0.17) if high else rocks.uniform(0.035, 0.155)
    obstacle = Patch(start_x + length, y, height, length, width, mu)
    patches = []
    if present:
        patches.append(obstacle)
        if high:
            # Disjoint in x. Mixed occlusion amid a second opposing step.
            patches.append(
                Patch(
                    start_x + 2 * length + 0.155,
                    -side * other.uniform(0.17, 0.50),
                    other.uniform(0.10, 0.17),
                    0.12,
                    other.uniform(0.15, 0.34),
                    mu,
                )
            )
    terrain = replace(base, patches=tuple(patches))
    return replace(trial, scene=base, motor=plant.motor, variants=(base, terrain))


def simulate(seed, split, index, *, native=True, workers=1):
    case = scenario(seed, split, index)
    rig, snap = start(case, 1)
    trace = roll(rig, snap, case.plans, native=native, workers=workers)
    n = len(case.plans)
    ticks = trace.touch()
    times = (
        20 * np.arange(ticks.shape[1])[:, None]
        + 2 * np.arange(trace.force.shape[2])[None, :]
    )
    first = np.where(trace.force > THRESHOLD_N, times[None], 65535).min((1, 2))
    sample = dict(
        past=case.past,
        encoder=snap.history.encoder[0].astype("<f4"),
        gyro=snap.history.gyro[0].astype("<f4"),
        disparity=snap.observation,
        plans=case.plans,
        path=trace.path().astype("<f4"),
        tilt=trace.tilt()[:, 1:].reshape(n, 20, 5).max(-1).astype("<f4"),
        peak=trace.force.max((1, 2)).astype("<f4"),
        touch=ticks.reshape(n, 20, 5).any(-1),
        sampled=trace.touch(endpoints_only=True).reshape(n, 20, 5).any(-1),
        first_ms=first.astype("<u2"),
    )
    if split in ALTERNATE:
        # A negative control shows what happens if the sensor appears to
        # observe clear ground instead. The actual labels must not change.
        _, clear = start(case, 0)
        if not np.array_equal(snap.state, clear.state):
            raise RuntimeError(f"premature terrain influence in {index}")
        sample["substitute"] = clear.observation
    return sample
