"""Static articulated stereo fixtures with known surface extent.

Only the simulated sensor receives a physical scene. The evaluation target
contains the entire terrain, including cells hidden from both cameras.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
from functools import lru_cache
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np

from rover_dynamics.scene import Patch, Scene, xml
from rover_replay.records import natural
from terrain_forecast import preview as grid, sensor
from terrain_forecast.fork import generate

SEED = 386127
PARTS = {
    "fit": (12288, 3529),
    "dev": (1024, 3533),
    "test": (2048, 3539),
    "oblique": (1024, 3541),
    "corrupted": (1024, 3547),
}
FRAMES = 5


@dataclass(frozen=True)
class Solid:
    kind: str
    x: float
    y: float
    radius_x: float
    radius_y: float
    height: float
    yaw: float

    def surface(self, x, y):
        dx, dy = x - self.x, y - self.y
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        a = (dx * c + dy * s) / self.radius_x
        b = (dy * c - dx * s) / self.radius_y
        if self.kind == "block":
            return np.where((abs(a) <= 1.0) & (abs(b) <= 1.0), self.height, 0.0)
        if self.kind == "dome":
            return self.height * np.sqrt(np.maximum(0.0, 1.0 - a * a - b * b))
        if self.kind == "disc":
            return np.where(a * a + b * b <= 1.0, self.height, 0.0)
        raise ValueError("unrecognized solid")

    def install(self, node):
        if self.kind == "disc":
            node.set("type", "cylinder")
            node.set("size", f"{self.radius_x} {self.height / 2}")
        elif self.kind == "dome":
            node.set("type", "ellipsoid")
            node.set("size", f"{self.radius_x} {self.radius_y} {self.height}")
            node.set("pos", f"{self.x} {self.y} 0")
        elif self.kind != "block":
            raise ValueError("unrecognized optical fixture")
        node.set("quat", f"{np.cos(self.yaw / 2)} 0 0 {np.sin(self.yaw / 2)}")


def layout(seed, part, index):
    if part not in PARTS:
        raise ValueError("unknown stereo split")
    count, domain = PARTS[part]
    natural(seed, 0, 2**32 - 1)
    natural(index, 0, count - 1)
    streams = np.random.SeedSequence([seed, domain, index]).spawn(3)
    geometry, optical, noise = map(np.random.default_rng, streams)
    hard = optical.random() < 0.5
    variant = "degraded" if hard else "fit"
    camera = generate(int(optical.integers(2**32)), variant, index).sensor
    if part == "corrupted":
        camera = replace(
            camera,
            sigma_px=optical.uniform(0.75, 1.20),
            missing=optical.uniform(0.52, 0.78),
            speckle=0.024,
            roll=optical.uniform(-0.04, 0.04),
            yaw=optical.uniform(-0.04, 0.04),
            pitch=optical.uniform(-0.045, 0.045),
            disparity_bias=optical.uniform(-0.52, 0.52),
        )
    number = int(geometry.choice(4, p=[0.15, 0.38, 0.37, 0.10]))
    solids = []
    for j in range(number):
        if part == "oblique":
            kind = str(geometry.choice(["dome", "disc", "block"], p=[0.4, 0.2, 0.4]))
            yaw = geometry.uniform(-1.4, 1.4)
            rx = geometry.uniform(0.08, 0.29)
            ry = geometry.uniform(0.08, 0.32)
        else:
            kind = str(geometry.choice(["block", "dome"], p=[0.85, 0.15]))
            yaw = 0.0 if geometry.random() < 0.75 else geometry.uniform(-0.32, 0.32)
            rx = geometry.uniform(0.085, 0.25)
            ry = geometry.uniform(0.11, 0.31)
        if kind == "disc":
            ry = rx
        extent = abs(rx * np.cos(yaw)) + abs(ry * np.sin(yaw))
        lower = max(0.78 + extent, 0.78 + rx)
        x = geometry.uniform(max(1.0, lower), 2.72)
        y = geometry.uniform(-0.92, 0.92)
        h = geometry.uniform(0.023, 0.168)
        solids.append(Solid(kind, x, y, rx, ry, h, yaw))
    return tuple(solids), camera, int(noise.integers(2**32))


@lru_cache(maxsize=1)
def stationary():
    from rover_dynamics.run import Rig

    rig = Rig()
    state = rig.data.qpos.copy()
    state.flags.writeable = False
    return state


def fixture(solids):
    import mujoco as mj

    patches = tuple(
        Patch(s.x, s.y, s.height, s.radius_x, s.radius_y, 0.70) for s in solids
    )
    root = ET.fromstring(xml(Scene(patches=patches)))
    for j, s in enumerate(solids):
        s.install(root.find(f"./worldbody/geom[@name='patch_{j}']"))
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mj.MjData(m)
    data.qpos[:] = stationary()
    mj.mj_forward(m, data)
    if data.warning.number.any():
        raise RuntimeError("static camera fixture")
    return SimpleNamespace(model=m, data=data)


def target(solids, pose):
    rows, cols = np.indices(grid.SHAPE[1:])
    x = grid.X_MIN + (cols + 0.5) * grid.RES
    y = grid.Y_MIN + (rows + 0.5) * grid.RES
    c, s = np.cos(pose[2]), np.sin(pose[2])
    east = pose[0] + c * x - s * y
    north = pose[1] + s * x + c * y
    z = np.zeros_like(x)
    for item in solids:
        z = np.maximum(z, item.surface(east, north))
    return z.astype("f4")


def generator(seed, slot):
    natural(seed, 0, 2**32 - 1)
    natural(slot, 0, FRAMES - 1)
    return np.random.default_rng([seed, 7321, slot] if slot else seed)


def render(seed, part, index):
    from rover_dynamics.run import planar

    solids, noise, key = layout(seed, part, index)
    rig = fixture(solids)
    depth = sensor.ideal(rig, noise)
    pose = planar(rig.data.qpos, rig.data.qvel)[0]
    frames = np.stack(
        [sensor.disparity(depth, generator(key, i), noise) for i in range(FRAMES)]
    )
    return frames, target(solids, pose)
