"""Generate one pair with reflected texture and two independent visibility tests."""

from __future__ import annotations
import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from hazard_map import blocks, corpus, features, world
from rover_dynamics.run import planar
from rover_replay.records import digest
from terrain_forecast import sensor as S
from visual_motion import render as R

SIZES = dict(
    fit=6144, dev=768, test=1536, oblique=768, degraded=768, unshaded=768, blank=192
)
SMALL = dict(fit=192, dev=96, test=32, oblique=32, degraded=32, unshaded=32, blank=16)
EVAL = tuple(SIZES)[2:]


def recipe(part, pilot=False):
    if part not in SIZES or type(pilot) is not bool:
        raise ValueError("stereo acquisition")
    seed = 826531 if pilot else 826513
    n = (SMALL if pilot else SIZES)[part]
    group = {"unshaded": "test", "blank": "test", "degraded": "corrupted"}.get(
        part, part
    )
    original = corpus.recipe(seed, group, n, 16)
    return dict(
        original,
        format="height-pair-1",
        pilot=pilot,
        part=part,
        group=group,
        opencv=cv2.__version__,
        capture=digest(Path(__file__).read_bytes()),
        render=digest(Path(R.__file__).read_bytes()),
    )


@dataclass(frozen=True)
class Light:
    horizontal: float
    elevation: float
    ambient: float
    albedo: tuple


def shade(s, points, light):
    """Outward unit normal in the local solid, then dot with a distant source."""
    c, b = np.cos(s.yaw), np.sin(s.yaw)
    dx, dy, z = (points - np.array([s.x, s.y, 0])).T
    x, y = dx * c + dy * b, dy * c - dx * b
    if s.kind == "dome":
        n = np.stack((x / s.radius_x**2, y / s.radius_y**2, z / s.height**2), 1)
    else:
        if s.kind == "disc":
            n = np.stack((x, y, np.zeros_like(z)), 1)
        else:
            xwall = (s.radius_x - abs(x)) < (s.radius_y - abs(y))
            n = np.stack((np.sign(x) * xwall, np.sign(y) * ~xwall, np.zeros_like(z)), 1)
        n[z >= s.height - 0.0001] = (0, 0, 1)
    n /= np.maximum(1e-8, np.linalg.norm(n, axis=1, keepdims=True))
    a = light.horizontal - s.yaw
    r = np.cos(light.elevation)
    top = np.sin(light.elevation)
    gain = np.maximum(0, n @ [np.cos(a) * r, np.sin(a) * r, top])
    return light.ambient + (1 - light.ambient) * gain / top


def images(rig, solids, camera, seed, *, degraded=False, unshaded=False):
    # The same object and illumination appear in both cameras, including
    # near-vertical surfaces with a nonzero offset on the texture atlas.
    rng = np.random.default_rng([seed, 51091])
    material = str(rng.choice(("gravel", "dust", "bands"), p=[0.70, 0.20, 0.10]))
    tiles = R.surface(seed, material)
    light = Light(
        rng.uniform(-np.pi, np.pi),
        rng.uniform(0.68, 1.36),
        rng.uniform(0.33, 0.82),
        tuple(rng.uniform(0.69, 1.28, size=len(solids))),
    )
    left, right, rotation = S.optics(rig, camera)
    contrast = rng.uniform(0.69, 1.26)
    sigma = rng.uniform(0.42, 0.85)
    vertical = rng.uniform(-0.32, 0.32)
    gain = rng.uniform(0.88, 1.12)
    noise = rng.uniform(1, 3)
    if degraded:
        contrast = rng.uniform(0.45, 0.83)
        sigma = rng.uniform(0.95, 1.48)
        vertical = rng.choice([-1.0, 1.0]) * rng.uniform(0.46, 1.15)
        noise = rng.uniform(2.4, 5.6)
    _, lens = R.directions()

    def view(eye, second):
        ray = R.cast(rig, eye, rotation)
        # Sample reflectance only. The blank paint option suppresses the
        # box-specific shading in the moving-camera renderer.
        g = R.paint(rig, ray, tiles, "blank")
        if not unshaded:
            for j, s in enumerate(solids):
                idx = rig.model.geom("patch_" + str(j)).id
                hits = ray.which == idx
                if hits.any():
                    g[hits] *= light.albedo[j] * shade(s, ray.point[hits], light)
        g = cv2.GaussianBlur((128 + (g - 128) * contrast) * lens, (0, 0), sigma)
        if second:
            g = cv2.warpAffine(
                g,
                np.array([[1.0, 0.0, 0.0], [0.0, 1.0, vertical]]),
                (R.WIDTH, R.HEIGHT),
                borderMode=cv2.BORDER_REPLICATE,
            )
            g *= gain
        g += rng.standard_normal(S.SHAPE, dtype="f4") * noise
        return g.round().clip(0, 255).astype("u1")

    return np.stack([view(left, False), view(right, True)])


def render(spec, i):
    solids, camera, seed = world.layout(spec["seed"], spec["group"], i)
    rig = world.fixture(solids)
    pose = planar(rig.data.qpos, rig.data.qvel)[0]
    truth = world.target(solids, pose)
    part = spec["part"]
    if part == "blank":
        pair = np.full((2, *S.SHAPE), 128, "u1")
    else:
        pair = images(
            rig,
            solids,
            camera,
            seed,
            degraded=part == "degraded",
            unshaded=part == "unshaded",
        )
    return pair, truth


def check(data, n):
    if set(data) != {"pairs", "height"}:
        raise ValueError("stereo fields")
    p, z = data["pairs"], data["height"]
    if (
        p.shape != (n, 2, *S.SHAPE)
        or p.dtype != np.uint8
        or z.shape != (n, *features.PLAN)
        or z.dtype != np.float32
        or not np.isfinite(z).all()
        or z.min() < 0
        or z.max() > 0.17
    ):
        raise ValueError("invalid stereo capture")


def build(root, part, *, pilot=False, verify=False, progress=None):
    spec = recipe(part, pilot)

    def generate(first, n, name):
        p, z = zip(*(render(spec, k) for k in range(first, first + n)))
        return dict(pairs=np.stack(p), height=np.stack(z))

    return blocks.build(
        root / part, spec, generate, check, verify=verify, progress=progress
    )


def main():
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("parts", choices=SIZES, nargs="+")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    for part in a.parts:
        print(
            build(
                a.root,
                part,
                pilot=a.pilot,
                verify=a.verify,
                progress=lambda x: print(x, flush=True),
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
