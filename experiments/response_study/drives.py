"""Mixed time constants, grip and command profiles on a level surface.

Generate independent fit and validation windows plus four matched physical
interventions. The predictor never receives specimen identity or settings.
"""

from __future__ import annotations
from dataclasses import replace
import numpy as np

from rover_dynamics.episodes import draw, BLOCK
from rover_dynamics.observations import relative
from rover_replay.records import natural

SEED = 296741
NAMES = {
    "fit": (24576, 547),
    "dev": (2048, 557),
    "reference": (2048, 563),
    "lag": (2048, 563),
    "slippery": (2048, 563),
    "combined": (2048, 563),
}
PAIRED = tuple(NAMES)[2:]


def signal(random):
    """Include onsets, intervening steady histories and rolling context."""
    mode = random.random()
    count = 60
    if mode < 0.33:
        choices = []
        while len(choices) < count:
            hold = int(random.integers(2, 18))
            v = random.uniform(-0.66, 0.9)
            w = random.uniform(-0.55, 0.55)
            if random.random() < 0.12:
                v = w = 0.0
            choices.extend([(v, w)] * hold)
        v, w = np.asarray(choices[:count]).T
    else:
        index = np.arange(count)
        spacing = int(random.integers(3, 13))
        nodes = np.arange(0, count + spacing, spacing)
        if mode < 0.64:
            v = np.interp(index, nodes, random.uniform(-0.46, 0.92, len(nodes)))
            w = np.interp(index, nodes, random.uniform(-0.66, 0.66, len(nodes)))
        else:
            v = np.interp(index, nodes, random.uniform(0.12, 0.85, len(nodes)))
            w = np.interp(index, nodes, random.normal(0, 0.19, len(nodes)))
            phase = random.uniform(0.0, 2 * np.pi)
            w += random.uniform(-0.26, 0.26) * np.sin(
                index * random.uniform(0.08, 0.25) + phase
            )
            if random.random() < 0.28:
                v *= np.minimum(1, np.arange(count)[::-1] / random.uniform(4, 30))
    sides = np.column_stack((v - w, v + w))
    sides /= np.maximum(1.0, np.abs(sides).max(1, keepdims=True) / 0.95)
    # First two seconds are warmup, followed by the measured 2 s window.
    start = random.random()
    if start < 0.16:
        sides[:40] = 0.0
    elif start < 0.56:
        sides[: int(random.integers(20, 40))] = 0.0
    elif start < 0.62:
        sides[:40] = sides[0]
    return np.vstack([sides, np.zeros((10, 2))]).astype("f4")


def specimen(seed, part, i):
    natural(seed, 0, 2**32 - 1)
    if part not in NAMES:
        raise ValueError("response partition")
    limit, domain = NAMES[part]
    natural(i, 0, limit - 1)
    streams = np.random.SeedSequence([seed, domain, i]).spawn(4)
    base, actuator, friction, policy = map(np.random.default_rng, streams)
    plant = draw(int(base.integers(2**32)), "reference", i)
    if part in PAIRED:
        slow = part in ("lag", "combined")
        loose = part in ("slippery", "combined")
        dmin, dmax = (6, 10) if slow else (0, 5)
        tmin, tmax = (0.21, 0.33) if slow else (0.035, 0.17)
    else:
        # Mix familiar plants with a continuous region spanning the gap.
        kind = actuator.integers(4)
        dmin, dmax = [(0, 5), (6, 10), (0, 11), (0, 11)][kind]
        tmin, tmax = [(0.035, 0.17), (0.21, 0.33), (0.03, 0.36), (0.03, 0.36)][kind]
        loose = friction.random() < 0.45
    delay = tuple(map(int, actuator.uniform(dmin, dmax, 2)))
    response = tuple(map(float, actuator.uniform(tmin, tmax, 2)))
    motor = dict(plant.motor, delay=delay, response_s=response)
    grip = friction.uniform(0.12, 0.225) if loose else friction.uniform(0.27, 1.10)
    floor = replace(plant.scene, grip=grip, patches=())
    return floor, motor, signal(policy)


def simulate(seed, part, i):
    from rover_dynamics.run import Rig, Motor

    floor, motor, action = specimen(seed, part, i)
    rig = Rig(floor, Motor(**motor))
    points = []
    for k, command in enumerate(action):
        for _ in range(BLOCK):
            state = rig.tick(*map(float, command))
            if state.belly:
                raise RuntimeError(
                    f"unexpected non-tire contact on flat terrain in {part}/{i}"
                )
        if k >= 20:
            points.append(state)
    poses = np.stack([x.pose for x in points])
    poses[:, 2] = np.unwrap(poses[:, 2])
    return dict(
        request=action[20:],
        rate=np.stack([x.rates for x in points]).astype("f4"),
        twist=np.stack([x.twist for x in points]).astype("f4"),
        path=relative(poses[None, 20:], poses[None, 19])[0].astype("f4"),
    )
