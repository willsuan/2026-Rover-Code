"""Independent horizontal-ray and vertical-face intersections for depth trials.

The observer receives only cameras and ordinary timed measurements. The
scoring geometry and the noiseless depth are kept on the evaluator side.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
from functools import lru_cache

import numpy as np
from .camera import RGBD
from .clock import Stamp
from .ground import Mount
from .records import finite


@dataclass(frozen=True, slots=True)
class Step:
    start: float
    stop: float
    right: float
    left: float
    elevation: float

    def __post_init__(self):
        if not (
            finite(self.start, self.stop, self.right, self.left, self.elevation)
            and 0 < self.start < self.stop
            and self.right < self.left
            and 0 < abs(self.elevation) <= 2.0
        ):
            raise ValueError("step_bounds")


@dataclass(frozen=True, slots=True)
class Scene:
    seed: int
    slope: float
    cross: float
    feature: Step | None
    gap: Step | None = None
    pitch_bias: float = 0.0
    height_bias: float = 0.0
    dropout: float = 0.06
    noise_px: float = 0.12
    spikes: float = 0.0001


@lru_cache(maxsize=12)
def _rays(camera):
    v, u = np.mgrid[: camera.height, : camera.width]
    return ((u - camera.cx) / camera.fx).astype(np.float32), (
        (v - camera.cy) / camera.fy
    ).astype(np.float32)


def directions(mount, bias=0.0):
    # Compose the pitch and horizontal bearing explicitly, with an independent
    # expression for the synthetic ray for each sensor pixel.
    right, down = _rays(mount.camera)
    r = mount.roll_rad
    side = -right * math.cos(r) + down * math.sin(r)
    high = -down * math.cos(r) - right * math.sin(r)
    p = mount.down_rad + bias
    along = math.cos(p) + math.sin(p) * high
    z = -math.sin(p) + math.cos(p) * high
    a = mount.pose.yaw
    return (
        along * math.cos(a) - side * math.sin(a),
        along * math.sin(a) + side * math.cos(a),
        z,
    )


def _slab(origin, direction, lower, upper):
    nonzero = direction != 0.0
    a = (lower - origin) / np.where(nonzero, direction, 1.0)
    b = (upper - origin) / np.where(nonzero, direction, 1.0)
    inside = lower <= origin <= upper
    return (
        np.where(nonzero, np.minimum(a, b), -np.inf if inside else np.inf),
        np.where(nonzero, np.maximum(a, b), np.inf if inside else -np.inf),
    )


def cast(mount: Mount, scene: Scene):
    """Return axial metres, plus true surface coordinates for texturing only."""
    vx, vy, vz = directions(mount, scene.pitch_bias)
    ox, oy = mount.pose.x, mount.pose.y
    oz = mount.height_m + scene.height_bias
    h = oz - scene.slope * ox - scene.cross * oy
    fall = scene.slope * vx + scene.cross * vy - vz
    floor = np.divide(h, fall, out=np.full_like(vx, np.inf), where=fall > 1e-6)
    f = scene.feature
    if f:
        x1, x2 = _slab(ox, vx, f.start, f.stop)
        y1, y2 = _slab(oy, vy, f.right, f.left)
        entry = np.maximum(x1, y1)
        exit = np.minimum(x2, y2)
        if f.elevation < 0:
            # Ground removed over the opening. An edge can hide the bottom.
            over = (entry <= floor) & (floor < exit) & np.isfinite(floor)
            bottom = np.divide(
                h - f.elevation, fall, out=np.full_like(floor, np.inf), where=over
            )
            floor = np.where(over, np.minimum(bottom, exit), floor)
        else:
            a, b = _slab(h, -fall, 0.0, f.elevation)
            entry = np.maximum(entry, a)
            hit = (entry > 0) & (entry <= np.minimum(exit, b))
            floor = np.where(hit, np.minimum(entry, floor), floor)
    visible = (floor > 0.15) & (floor <= 6.0)
    t = np.where(visible, floor, 0.0)
    return np.where(visible, floor, np.nan), (ox + vx * t, oy + vy * t, oz + vz * t)


def capture(mount, scene, *, ms=1000, seq=1, epoch=1):
    truth, (x, y, _) = cast(mount, scene)
    # Quantize in inverse depth. No perfect-plane labels or masks cross the API.
    rng = np.random.default_rng(scene.seed)
    factor = 0.12 * mount.camera.fx
    raw = factor / truth
    noisy = raw + rng.normal(0, scene.noise_px, truth.shape)
    rounded = np.round(noisy * 16) / 16
    z = np.divide(factor, rounded, out=np.full_like(rounded, np.nan), where=rounded > 0)
    mode = rng.random(z.shape)
    z[mode < scene.dropout] = np.nan
    z[mode > 1.0 - scene.spikes] *= 0.66
    if scene.gap:
        q = scene.gap
        z[(x > q.start) & (x < q.stop) & (y > q.right) & (y < q.left)] = np.nan
    return RGBD(
        Stamp(epoch, ms, 1),
        Stamp(epoch, ms, 1),
        seq,
        mount.calibration,
        mount.camera,
        np.zeros(truth.shape, np.uint8),
        z.astype(np.float32),
    )


CASES = (
    "flat",
    "ramp",
    "cross",
    "outside",
    "rise",
    "curb",
    "drop",
    "trench",
    "gap",
    "blank",
    "excess",
)


def scenario(seed: int, kind: str):
    rng = np.random.default_rng(seed)

    def draw(a, b):
        return float(rng.uniform(a, b))

    def signed(a, b):
        return draw(a, b) * (-1 if rng.integers(2) else 1)

    sx, sy = draw(-0.04, 0.04), draw(-0.035, 0.035)
    start, width, center = draw(0.93, 1.78), draw(0.28, 0.60), draw(-0.40, 0.40)
    end = start + draw(0.38, 0.92)
    rect = (start, end, center - width / 2, center + width / 2)
    feature = gap = None
    loss = draw(0.01, 0.13)
    if kind == "flat":
        sx = sy = 0.0
    elif kind == "ramp":
        sx = signed(0.065, 0.135)
    elif kind == "cross":
        sy = signed(0.08, 0.14)
    elif kind == "rise":
        feature = Step(*rect, draw(0.16, 0.50))
    elif kind == "curb":
        feature = Step(start, end, -1.4, 1.4, draw(0.11, 0.18))
    elif kind == "drop":
        feature = Step(*rect, -draw(0.18, 0.60))
    elif kind == "trench":
        feature = Step(start, end, -1.4, 1.4, -draw(0.22, 0.55))
    elif kind == "gap":
        gap = Step(*rect, -0.4)
    elif kind == "blank":
        loss = 1.0
    elif kind == "outside":
        y0 = signed(0.92, 1.17)
        feature = Step(start, end, y0 - 0.15, y0 + 0.15, draw(0.12, 0.48))
    elif kind == "excess":
        sx = signed(0.24, 0.34)
    else:
        raise ValueError("ground_case")
    return Scene(
        seed,
        sx,
        sy,
        feature,
        gap,
        draw(-0.005, 0.005),
        draw(-0.006, 0.006),
        loss,
        draw(0.05, 0.20),
    )
