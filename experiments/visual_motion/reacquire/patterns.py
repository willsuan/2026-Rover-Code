"""Render four simultaneous alternatives on each new trajectory.

The extra surfaces keep a small residual from the same gravel. A second,
orthogonal stripe component distinguishes the crossed condition.
"""

from __future__ import annotations

from copy import copy
from dataclasses import replace
import cv2
import numpy as np

from rover_replay.records import natural
from .. import scene as S, render as R
from . import data

VIEWS = ("gravel", "bands", "broad", "crossed")
SIZE = 2048
SEED = 629371
PILOT = 629387


def pattern(seed, gravel, crossed):
    rng = np.random.default_rng([seed, 87991])
    angle = rng.uniform(-np.pi, np.pi)
    period = rng.uniform(18, 42)
    y, x = np.ogrid[: R.TILE, : R.TILE]
    c, s = np.cos(angle), np.sin(angle)
    scale = 2 * np.pi / period
    stripe = np.cos((c * x + s * y) * scale)
    if crossed:
        stripe += 0.7 * np.cos((c * y - s * x) * (scale / 1.3))
    shade = 42 * stripe.astype("f4")
    return tuple(
        np.ascontiguousarray(
            np.clip(
                126 + 0.24 * (base - 126) + cv2.GaussianBlur(shade, (0, 0), sigma),
                14,
                240,
            ),
            dtype="f4",
        )
        for base, sigma in zip(gravel, (0.45, 1.35, 3.6), strict=True)
    )


def cameras(case):
    texture = case.texture
    exposure = case.optical
    gravel = R.Renderer(texture, exposure)
    bands = R.Renderer(texture, replace(exposure, material="bands"))
    result = dict(gravel=gravel, bands=bands)
    for name in ("broad", "crossed"):
        other = copy(gravel)
        other.tiles = pattern(texture, gravel.tiles, name == "crossed")
        result[name] = other
    return result


def draw(seed, index):
    natural(index, 0, SIZE - 1)
    case = S.draw(seed, "compound", index)
    start = int(np.random.default_rng([seed, index, 3, 584517]).integers(5, 27))
    return case, start, start + 9


def acquire(seed, index):
    case, start, end = draw(seed, index)
    event = case.event()
    rig = S.Rig(event.scene, S.Motor(**event.motor))
    rig.reset()
    renderers = cameras(case)
    offset = S.noise(case.errors)
    up = rig.data.body("base_link").xmat.reshape(3, 3)[2].copy() + offset.up
    gyro = np.zeros((data.TICKS + 1, 3))
    gyro[0] = rig.data.qvel[3:6] + offset.gyro[0]
    commands = np.zeros((data.TICKS, 2))
    commands[: 5 * end] = event.actions[: 5 * end]
    poses = []
    pixels = {k: [] for k in VIEWS}
    for step, u in enumerate(commands[: 5 * end], 1):
        state = rig.tick(*map(float, u))
        gyro[step] = rig.data.qvel[3:6] + offset.gyro[step]
        if step in (5 * start, 5 * end):
            poses.append(state.pose)
            for key, camera in renderers.items():
                pair = camera.capture(rig, step // 5)
                pixels[key].append(np.stack((pair.left, pair.right)))
    truth = S.relative(np.array(poses[1:])[None], poses[0][None])[0, 0, :2]
    common = dict(
        index=np.array([start, end], dtype="i4"),
        commands=commands,
        up=up,
        gyro=gyro,
        truth=truth,
    )
    return {k: dict(common, images=np.stack(v)) for k, v in pixels.items()}
