"""Construct paired camera interventions. Nothing here runs in the estimator."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import mujoco
import numpy as np

from keyframe_motion import cases
from rover_dynamics import episodes
from rover_dynamics.observations import relative
from rover_replay.records import digest, natural
from slip_recovery import screen
from visual_motion import scene
from .. import glare

SEEDS = {
    "dev": (813101, 815101),
    "cal": (813107, 815107),
    "a": (813121, 815121),
    "b": (813143, 815143),
    "c": (813157, 815157),
}
TEST = ("a", "b", "c")
GROUPS = ("hard", "random", "ordinary")
TAKE = 32
POPULATION = 1024
DAMAGE = ("glare", "sweep", "veil", "obstruction")
VIEWS = ("clean", *DAMAGE, "blank", "gap")
STEPS = scene.COUNT
H, W = scene.R.CAM.shape
V, U = np.ogrid[:H, :W]
V, U = (V + 0.5) / H, (U + 0.5) / W


def plan(pool: Path, part: str):
    if part not in SEEDS:
        raise ValueError("unknown exposure block")
    seed, ordinary = SEEDS[part]
    path = pool / str(seed)
    cfg, chunks, identity = episodes.inventory(path, "compound")
    if (
        cfg["seed"] != seed
        or cfg["episodes"] != POPULATION
        or cfg["chunk"] != 64
        or cfg["numpy"] != np.__version__
        or cfg["simulator"] != mujoco.mj_versionString()
        or cfg["generator"]
        != {
            k: digest(Path(episodes.__file__).with_name(k).read_bytes())
            for k in (
                "scene.py",
                "run.py",
                "episodes.py",
                "snapshot.py",
                "placeholder.json",
            )
        }
    ):
        raise ValueError("different exposure population")
    labels, ids = [], []
    for chunk in chunks:
        arrays = episodes.load_chunk(path, chunk)
        labels.append(np.stack(screen.labels(arrays)))
        ids.extend(screen.identify(arrays, i) for i in range(chunk["count"]))
    if len(ids) != POPULATION or len(set(ids)) != POPULATION:
        raise ValueError("duplicate or incomplete exposure population")
    groups = screen.rank(*np.concatenate(labels, axis=1), n=TAKE, seed=seed)
    rows = []
    for group in GROUPS[:-1]:
        rows.extend(
            cases.Example(cases.new_motion(seed, i, "normal"), group, "normal", ids[i])
            for i in groups[group]
        )
    rows.extend(
        cases.Example(scene.draw(ordinary, "test", i), "ordinary", "normal")
        for i in range(TAKE)
    )
    return identity, tuple(rows)


@dataclass(frozen=True)
class Input:
    up: np.ndarray
    requests: np.ndarray
    rates: np.ndarray
    frames: tuple

    def blocks(self):
        for i in range(1, STEPS + 1):
            j = (i - 1) * episodes.BLOCK
            # Never even read an unscheduled pair.
            yield (
                i,
                self.requests[j : j + episodes.BLOCK],
                self.rates[j : j + episodes.BLOCK + 1],
                self.frames[i] if i % 2 == 0 else None,
            )


def acquire(example):
    c = replace(example.case, dropped=tuple(range(1, STEPS, 2)))
    sensors, trace = scene.acquire(c)
    truth = relative(
        trace.pose[None, episodes.BLOCK :: episodes.BLOCK], trace.pose[None, 0]
    )[0]
    source = screen.identify({k: getattr(trace, k)[None] for k in episodes.LAYOUT}, 0)
    if example.physics is not None and source != example.physics:
        raise ValueError("physics mismatch after rendering")
    row = dict(
        seed=c.seed,
        draw=c.index,
        group=example.group,
        physics=source,
        motion=scene.identify([sensors.start_up, sensors.command, sensors.gyro, truth]),
    )
    return (
        row,
        Input(sensors.start_up, sensors.command, sensors.gyro, sensors.frames),
        truth,
    )


def stamp(frames):
    if len(frames) != STEPS + 1 or any(frames[1::2]):
        raise ValueError("invalid camera clock")
    return dict(
        **glare.stamps(frames),
        absent=[j for j in range(0, STEPS + 1, 2) if frames[j] is None],
    )


@dataclass(frozen=True)
class Effect:
    """A random trajectory in angular image coordinates, independent of the rover."""

    reverse: bool
    onset: float
    length: float
    center: float
    phase: float
    radius_x: float
    radius_y: float
    parallax: float
    balance: tuple
    strength: float
    base: float

    @classmethod
    def draw(cls, seed, draw, view):
        key = {"sweep": 189, "veil": 197, "obstruction": 211}[view]
        rng = np.random.default_rng([seed, draw, key])

        def between(lo, hi):
            return float(rng.uniform(lo, hi))

        width, height = {
            "sweep": ((0.14, 0.32), (0.19, 0.37)),
            "veil": ((0.17, 0.42), (0.24, 0.51)),
            "obstruction": ((0.13, 0.25), (0.15, 0.30)),
        }[view]
        eye = (1.0, between(0.27, 0.97))
        return cls(
            bool(rng.integers(2)),
            between(-0.16, 0.22),
            between(0.64, 1.12),
            between(0.31, 0.60),
            between(0, 2 * np.pi),
            between(*width),
            between(*height),
            between(0.04, 0.18),
            eye if rng.integers(2) else eye[::-1],
            between(260, 435),
            between(46, 92),
        )

    def apply(self, raw, index, eye, view):
        t = (index / STEPS - self.onset) / self.length
        if not 0 < t < 1 and view != "veil":
            return raw
        # The blob moves in front of the cameras, never with simulated pose.
        cx = -0.12 + 1.24 * (1 - t if self.reverse else t)
        cy = self.center + 0.12 * np.sin(2 * np.pi * t + self.phase)
        u = (U - cx + (eye - 0.5) * self.parallax) / self.radius_x
        v = (V - cy) / self.radius_y
        distance = u * u + v * v
        amount = np.sin(np.pi * np.clip(t, 0, 1)) ** 2
        if view == "sweep":
            effect = amount * self.balance[eye]
            lamp = self.base + self.strength * np.exp(-0.5 * distance)
            image = (1 - 0.47 * effect) * raw + effect * lamp
        elif view == "veil":
            # A convex mix creates radiometric drift without rail hits.
            blend = 0.12 + 0.12 * amount + 0.68 * np.exp(-0.5 * distance)
            level = (
                178 + 38 * self.balance[eye] + 12 * np.cos(self.phase + 4 * np.pi * t)
            )
            image = (1 - blend) * raw + blend * level
        elif view == "obstruction":
            # Texture and silhouette move together, so this distractor can
            # produce real, but irrelevant, cross-correlation peaks.
            alpha = np.clip((1.06 - distance) * 8, 0, 1)
            textile = (
                38
                + 11 * np.sin(15 * u + 8 * v + self.phase)
                + 9 * np.cos(21 * v - 7 * u)
            )
            image = (1 - alpha) * raw + alpha * textile
        else:
            raise ValueError("unrecognized optical intervention")
        return np.rint(image).clip(0, 255).astype("u1")


def intervene(clean: Input, view: str, seed: int, draw: int):
    natural(seed, 0, 2**32 - 1)
    natural(draw, 0, 2**32 - 1)
    if (
        view not in VIEWS
        or len(clean.frames) != STEPS + 1
        or any(f is None for f in clean.frames[::2])
    ):
        raise ValueError("expected complete scheduled source exposures")
    if view == "clean":
        return clean
    first = 2 * int(np.random.default_rng([seed, draw, 221]).integers(3, 21))
    effect = Effect.draw(seed, draw, view) if view in DAMAGE[1:] else None

    def apply(i, pair):
        if i % 2:
            return None
        if view == "glare":
            return glare.saturate(pair, i)
        if effect is None:
            if not first <= i < first + 8:
                return pair
            if view == "gap":
                return None
            return replace(
                pair,
                left=np.full_like(pair.left, 255),
                right=np.full_like(pair.right, 255),
            )
        return replace(
            pair,
            left=effect.apply(pair.left, i, 0, view),
            right=effect.apply(pair.right, i, 1, view),
        )

    return replace(clean, frames=tuple(apply(i, f) for i, f in enumerate(clean.frames)))
