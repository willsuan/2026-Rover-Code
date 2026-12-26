"""Artificial radiometry on recorded stereo. Never called by the estimator."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from stereo_quality.data import Images

from ..devon import CAMERA

VIEWS = ("original", "glare", "asymmetric", "veil")
DEVELOPMENT = (22,)
CHECK = (8, 21)
EVALUATE = (12, 20)
PERIOD = {"glare": 43, "asymmetric": 31, "veil": 37}
Y, X = np.ogrid[: CAMERA.height, : CAMERA.width]
X = (X.astype("f4") + 0.5) / CAMERA.width
Y = (Y.astype("f4") + 0.5) / CAMERA.height


@dataclass(frozen=True)
class Pass:
    reverse: bool
    phase: float
    y: float
    width: float
    height: float
    amplitude: float
    offset: float
    side: int


@lru_cache(maxsize=32)
def parameters(view, section, cycle):
    # A deterministic draw for each sweep. Never seed with image content,
    # a ground-truth position or a score. The two eyes share one draw.
    rng = np.random.default_rng((149263, VIEWS.index(view), section, cycle))
    return Pass(
        bool(rng.integers(2)),
        float(rng.uniform(0, 2 * np.pi)),
        float(rng.uniform(0.43, 0.68)),
        float(rng.uniform(0.16, 0.26)),
        float(rng.uniform(0.19, 0.34)),
        float(rng.uniform(265, 370)),
        float(rng.uniform(45, 86)),
        int(rng.integers(2)),
    )


def expose(raw, eye, p, t, view):
    # Smooth sub-frame illumination changes only. The terrain never moves.
    x = -0.08 + 1.16 * (1 - t if p.reverse else t)
    y = p.y + 0.13 * np.sin(2 * np.pi * t + p.phase)
    pulse = np.sin(np.pi * t) ** 2
    if view == "asymmetric":
        # Flare in a single optical train can destroy a stereo
        # correspondence even though the other eye still sees the surface.
        x += 0.21 * (eye - 0.5)
        y += 0.18 * (eye - 0.5)
    u = (X - x) / p.width
    v = (Y - y) / p.height
    g = np.exp(-0.5 * (u * u + v * v))
    if view == "glare":
        out = (1 - 0.42 * pulse) * raw + pulse * (p.offset + p.amplitude * g)
    elif view == "asymmetric":
        # Darken and quantize one eye under the independent gain response.
        if eye == p.side:
            out = (1 - 0.75 * pulse) * raw + pulse * (p.offset + 1.22 * p.amplitude * g)
        else:
            out = (1 - 0.90 * pulse) * raw + pulse * (9 + 16 * g)
    elif view == "veil":
        # Strong local veiling light and global exposure compression, no
        # new rail hits. The original gradient can be only a few counts.
        level = 194 + 11 * np.cos(p.phase + 8 * np.pi * t) + 9 * eye
        blend = 0.17 + pulse * (0.55 + 0.25 * g)
        out = (1 - blend) * raw + blend * level
    else:
        raise ValueError("unknown radiometric change")
    return np.rint(out).clip(0, 255).astype("u1")


def apply(pair, section, index, view):
    if (
        type(pair) is not Images
        or pair.camera != CAMERA
        or type(index) is not int
        or index < 0
        or type(section) is not int
        or section not in (*DEVELOPMENT, *CHECK, *EVALUATE)
        or view not in VIEWS
        or (section in CHECK and view != "original")
    ):
        raise ValueError("invalid transfer input")
    if view == "original":
        return pair
    cycle, slot = divmod(index, PERIOD[view])
    p = parameters(view, section, cycle)
    t = (slot + 0.5) / PERIOD[view]
    return Images(
        CAMERA, expose(pair.left, 0, p, t, view), expose(pair.right, 1, p, t, view)
    )
