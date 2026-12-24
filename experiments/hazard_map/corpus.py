"""Generate raw stationary stereo bursts with independent terrain labels."""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np

from rover_replay.records import digest, natural, parse
from terrain_forecast import sensor, preview
from . import blocks, world


def recipe(seed, part, n, step=32):
    from mujoco import mj_versionString

    if part not in world.PARTS:
        raise ValueError("stereo partition")
    root = Path(__file__).resolve().parents[2]
    files = {
        "experiments/hazard_map": "corpus.py blocks.py world.py",
        "experiments/rover_dynamics": "run.py episodes.py scene.py snapshot.py placeholder.json",
        "experiments/terrain_forecast": "sensor.py preview.py fork.py corpus.py",
        "ros2_ws/src/rover_replay/rover_replay": "ground.py drive.py",
    }
    inputs = {
        f"{source}/{name}": digest((root / source / name).read_bytes())
        for source, group in files.items()
        for name in group.split()
    }
    return dict(
        format="static-stereo-1",
        scope="synthetic",
        seed=natural(seed, 0, 2**32 - 1),
        part=part,
        groups=natural(n, 1, world.PARTS[part][0]),
        chunk=natural(step, 1, 64),
        numpy=np.__version__,
        physics=mj_versionString(),
        inputs=inputs,
    )


def check(data, n):
    if set(data) != {"frames", "height"}:
        raise ValueError("unrecognized camera data")
    f, z = data["frames"], data["height"]
    if (
        f.shape != (n, world.FRAMES, *sensor.SHAPE)
        or f.dtype != np.uint16
        or z.shape != (n, *preview.SHAPE[1:])
        or z.dtype != np.float32
        or not np.isfinite(z).all()
        or z.min() < 0
        or z.max() > 0.17
    ):
        raise ValueError("stereo fixture dimensions or height")


def build(root, spec, *, verify=False, progress=None):
    def render(first, n, name):
        a, b = zip(
            *(
                world.render(spec["seed"], spec["part"], i)
                for i in range(first, first + n)
            )
        )
        return dict(frames=np.stack(a), height=np.stack(b))

    return blocks.build(
        root / spec["part"], spec, render, check, verify=verify, progress=progress
    )


def catalog(root, part):
    if part not in world.PARTS:
        raise ValueError("unknown stereo partition")
    folder = root / part
    desc = parse((folder / "recipe.json").read_bytes())
    spec = recipe(desc["seed"], part, desc["groups"], desc["chunk"])
    entries, identity = blocks.inventory(folder, spec)
    return spec, entries, identity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("parts", nargs="+", choices=world.PARTS)
    p.add_argument("--seed", type=int, default=world.SEED)
    p.add_argument("--count", type=int)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    for part in a.parts:
        n = a.count if a.count is not None else world.PARTS[part][0]
        print(
            build(
                a.root,
                recipe(a.seed, part, n),
                verify=a.verify,
                progress=lambda x: print(x, flush=True),
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
