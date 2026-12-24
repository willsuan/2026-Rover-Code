"""A synchronized gyro, wheel rates and real pixel correspondences in simulation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import hashlib

import numpy as np

from rover_dynamics import episodes as E
from rover_dynamics.run import Motor, Rig, Trace
from rover_dynamics.observations import relative
from rover_replay.records import natural, digest, canonical
from stereo_odometry import motion as M
from terrain_forecast import sensor as S
from wheel_localization import signals as W
from . import imu, render as R, geometry as G, optical as O

COUNT = E.TICKS // E.BLOCK
TRAIN = tuple(f"fit{i}" for i in range(4))
EXTRA = ("dust", "bands", "soft", "gap", "blind")
EVAL = ("test", *E.MATCHED, *EXTRA)
SIZES = {
    **dict.fromkeys(TRAIN, 768),
    "dev": 512,
    "calibration": 256,
    **dict.fromkeys(EVAL, 256),
    "test": 512,
}
MOUNT = G.Mount(R.CAM, M.transform(S.RIG.rotation(), S.OFFSET), 64)


@dataclass(frozen=True)
class ReadingNoise:
    wheel: np.ndarray
    gyro: np.ndarray
    up: np.ndarray


def noise(seed):
    rng = np.random.default_rng([seed, 97695])

    def calibrated(n, std, bias):
        offset = rng.normal(0.0, bias, (1, n))
        zero = offset + rng.normal(0.0, std / 10.0, (1, n))
        return offset + rng.normal(0.0, std, (E.TICKS + 1, n)) - zero

    return ReadingNoise(
        calibrated(6, 0.04, 0.012),
        calibrated(3, 0.007, 0.003),
        rng.normal(0.0, 0.003, 3),
    )


@dataclass(frozen=True)
class Case:
    seed: int
    kind: str
    index: int
    condition: str
    optical: R.Exposure
    texture: int
    errors: int
    dropped: tuple[int, ...]

    def event(self):
        return E.draw(self.seed, self.kind, self.index)


def draw(seed, part, index):
    natural(seed, 0, 2**32 - 1)
    natural(index, 0, 2**32 - 1)
    if part not in SIZES:
        raise ValueError("image partition")
    mixed = part in (*TRAIN, "dev", "calibration")
    key = (
        TRAIN.index(part) + 1
        if part in TRAIN
        else {"dev": 15, "calibration": 35}.get(part, 53)
    )
    home = np.random.SeedSequence([seed, 89363, key])
    vehicle = int(home.generate_state(1)[0])
    streams = np.random.SeedSequence([seed, key, index, 883]).spawn(4)
    rng, photo, material, errors = map(np.random.default_rng, streams)
    if mixed:
        kind = str(
            rng.choice(("test", *E.MATCHED), p=[0.42, 0.09, 0.08, 0.12, 0.12, 0.17])
        )
        condition = str(
            rng.choice(
                ("normal", "dust", "bands", "soft", "gap"),
                p=[0.55, 0.14, 0.08, 0.11, 0.12],
            )
        )
    else:
        kind = "compound" if part in EXTRA else part
        condition = part if part in EXTRA else "normal"
    mount = S.Noise(
        yaw=photo.normal(0.0, 0.004),
        pitch=photo.normal(0.0, 0.005),
        roll=photo.normal(0.0, 0.004),
        horizontal_m=photo.uniform(-0.007, 0.007),
        vertical_m=photo.uniform(-0.007, 0.007),
    )
    e = R.Exposure(
        mount=mount,
        noise=photo.uniform(1.0, 2.8),
        contrast=photo.uniform(0.83, 1.14),
        blur=photo.uniform(0.45, 0.8),
        flicker=photo.uniform(0.012, 0.05),
        stereo_gain=photo.uniform(0.96, 1.04),
        vertical_error=photo.uniform(-0.1, 0.1),
    )
    dropped = ()
    if condition in ("dust", "bands"):
        e = replace(e, material=condition)
    elif condition == "soft":
        e = replace(
            e,
            noise=photo.uniform(4.0, 7.0),
            blur=photo.uniform(0.85, 1.4),
            vertical_error=photo.uniform(-0.8, 0.8),
            contrast=photo.uniform(0.45, 0.7),
        )
    elif condition == "gap":
        first = int(photo.integers(6, 27))
        dropped = tuple(range(first, first + 8))
    elif condition == "blind":
        dropped = tuple(range(COUNT + 1))
    return Case(
        vehicle,
        kind,
        index,
        condition,
        e,
        int(material.integers(2**32)),
        int(errors.integers(2**32)),
        dropped,
    )


@dataclass(frozen=True)
class Acquisition:
    start_up: np.ndarray
    wheel: np.ndarray
    gyro: np.ndarray
    frames: tuple
    command: np.ndarray


def acquire(case):
    """Only Acquisition crosses the observation boundary. Keep the trace separate."""
    event = case.event()
    rig = Rig(event.scene, Motor(**event.motor))
    first = rig.reset()
    renderer = R.Renderer(case.texture, case.optical)
    offset = noise(case.errors)
    up = rig.data.body("base_link").xmat.reshape(3, 3)[2].copy() + offset.up

    def frame(i):
        return None if i in case.dropped else renderer.capture(rig, i)

    images = [frame(0)]
    states = [first]
    gyro = [rig.data.qvel[3:6].copy()]
    for i, u in enumerate(event.actions):
        states.append(rig.tick(*map(float, u)))
        gyro.append(rig.data.qvel[3:6].copy())
        if (i + 1) % E.BLOCK == 0:
            images.append(frame((i + 1) // E.BLOCK))
    trace = Trace.stack(event.actions, states)
    inputs = Acquisition(
        up,
        trace.rates + offset.wheel,
        np.stack(gyro) + offset.gyro,
        tuple(images),
        trace.commands.copy(),
    )
    return inputs, trace


def reduce(acquisition, *, retain=False):
    """Strictly causal. Every missing image consumes its own time slot."""
    a = acquisition
    attitude = imu.Attitude(a.start_up)
    observer = O.Observer(MOUNT)
    if len(a.frames) != COUNT + 1:
        raise ValueError("truncated acquisition")
    observer.start(a.frames[0])
    records = []
    for j in range(COUNT):
        start = j * E.BLOCK
        end = start + E.BLOCK
        delta = attitude.advance(a.gyro[start : end + 1])
        value = observer.observe(j + 1, a.frames[j + 1], delta)
        w = a.wheel[start : end + 1]
        mean = 0.5 * (w[1:] + w[:-1]).mean(0)
        summary = np.concatenate(
            [a.command[start:end].mean(0), mean, [delta.angle / W.DT]]
        )
        records.append((summary, value))
    reasons = {
        k: Counter(r.refusals[i] for _, r in records if r.refusals[i])
        for i, k in enumerate(O.SOLVERS)
    }
    out = dict(
        raw=np.stack([x for x, _ in records]).astype("f4"),
        images=np.stack([r.solutions for _, r in records]),
        quality=np.stack([r.quality for _, r in records]),
    )
    if retain:
        out.update(gyro=a.gyro.copy(), up=a.start_up.copy())
    return out, {k: dict(v) for k, v in reasons.items()}


def identify(data):
    h = hashlib.sha256()
    for a in data:
        x = np.ascontiguousarray(a)
        h.update(canonical([x.dtype.str, x.shape]))
        h.update(x.tobytes())
    return h.hexdigest()


def scene(case):
    inputs, simulation = acquire(case)
    data, reasons = reduce(inputs)
    truth = relative(
        simulation.pose[None, E.BLOCK :: E.BLOCK], simulation.pose[None, 0]
    )[0]
    data["truth"] = truth.astype("f4")
    motion = identify(
        [
            inputs.wheel,
            inputs.gyro,
            inputs.start_up,
            inputs.command,
            *vars(simulation).values(),
        ]
    )
    optics = identify(
        [im for x in inputs.frames if x is not None for im in (x.left, x.right)]
    )
    return dict(
        index=case.index,
        kind=case.kind,
        optical=case.condition,
        physics=motion,
        exposures=optics,
        gaps=list(case.dropped),
        rates=digest(data["raw"].tobytes()),
        reasons=reasons,
    ), data
