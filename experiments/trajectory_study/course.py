"""Generate matched virtual tracking courses with independent noise streams."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from rover_dynamics.episodes import draw
from rover_dynamics.scene import Scene, Patch
from rover_replay.records import natural
from terrain_forecast.fork import generate
from terrain_forecast.sensor import Noise
from .route import Route, MOVING, INTERVALS, LENGTH

PARTS = ("dev", "test", "lag", "higher", "poor_view", "combined")
DECISIONS = MOVING // INTERVALS


@dataclass(frozen=True)
class Course:
    route: Route
    ground: Scene
    motor: dict
    camera: Noise
    poses: np.ndarray
    sensors: np.ndarray
    images: np.ndarray
    proposals: np.ndarray
    outages: np.ndarray


def course(seed, part, index):
    natural(seed, 0, 2**32 - 1)
    natural(index, 0, 2**32 - 1)
    if part not in PARTS:
        raise ValueError("unknown course")
    # Match physical, camera and procedural draws for every test intervention.
    sources = np.random.SeedSequence(
        [seed, 811 if part == "dev" else 821, index]
    ).spawn(6)
    vehicle, geometry, world, sensing, camera, planning = map(
        np.random.default_rng, sources
    )
    mode = {"lag": "lag", "combined": "compound"}.get(part, "reference")
    sim = draw(int(vehicle.integers(2**32)), mode, index)
    route = Route(
        geometry.uniform(2.7, 3.15),
        geometry.uniform(-0.43, 0.43),
        geometry.uniform(-0.165, 0.165),
    )
    high = part in ("higher", "combined")
    poor = part in ("poor_view", "combined")
    patches = []
    count = int(world.choice(3, p=[0.18, 0.50, 0.32]))
    sign = world.choice([-1, 1])
    for j in range(count):
        x = world.uniform(1.01, 1.54) + j * 0.98
        angle = np.pi * x / route.length
        line = 0.5 * route.offset * (1 - np.cos(angle)) + route.bow * np.sin(angle) ** 2
        offset = sign * (-1) ** j * world.uniform(0.27, 0.69)
        height = world.uniform(0.093, 0.128) if high else world.uniform(0.024, 0.090)
        friction = (
            world.uniform(0.12, 0.225)
            if part == "combined"
            else world.uniform(0.28, 1.08)
        )
        patches.append(
            Patch(
                x,
                float(line + offset),
                height,
                world.uniform(0.09, 0.23),
                world.uniform(0.14, 0.30),
                friction,
            )
        )
    scene = replace(sim.scene, patches=tuple(patches))
    # Reuse the camera noise family from the paired stereo experiment.
    optics = generate(
        int(camera.integers(2**32)), "degraded" if poor else "fit", index
    ).sensor
    pose_error = sensing.normal(size=(DECISIONS, 3)) * [0.007, 0.007, 0.004]
    pose_error += sensing.normal(size=(1, 3)) * [0.004, 0.004, 0.003]
    noise = sensing.normal(size=(20 + LENGTH, 7)) * ([0.04] * 6 + [0.01])
    noise += sensing.normal(size=(1, 7)) * ([0.012] * 6 + [0.003])
    images = camera.integers(2**32, size=DECISIONS)
    proposals = planning.integers(2**32, size=DECISIONS)
    outage = np.zeros(DECISIONS, dtype=bool)
    if poor:
        i = int(camera.integers(6, 28))
        outage[i : i + 4] = True
    return Course(
        route, scene, sim.motor, optics, pose_error, noise, images, proposals, outage
    )
