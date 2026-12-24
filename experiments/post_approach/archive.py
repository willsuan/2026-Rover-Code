"""Run, resume or independently reproduce a paired post-approach study."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from corridor_study import panel
from corridor_study.choice import Settings
from corridor_study.models import Suite
from rover_replay.records import Profile, digest, natural, parse
from study_io import blocks
from trajectory_study.simulate import TICKS
from trajectory_study.route import MAX_SPEED
from . import optics, camera_trial, mission

SEED = 849821
SIZES = {"test": 256, "higher": 256, "combined": 320, "offset": 256}
VERSION = "post-approach-1"


def sources():
    from perception import post_check
    from rover_replay import post_lock, geometry
    from . import target, arrival, capture, physical, region

    result = panel.sources()
    for key, value in camera_trial.sources().items():
        result["camera/" + key] = value
    root = Path(__file__).resolve().parents[2]
    for mod in (
        post_check,
        post_lock,
        geometry,
        target,
        arrival,
        capture,
        physical,
        region,
        mission,
        blocks,
    ):
        x = Path(mod.__file__).resolve()
        result[str(x.relative_to(root))] = digest(x.read_bytes())
    result[str(Path(__file__).resolve().relative_to(root))] = digest(
        Path(__file__).read_bytes()
    )
    return result


def spec(part, n, chunk, seed, identities, settings):
    if part not in SIZES:
        raise ValueError("post trial condition")
    # Use the corridor study to enforce its predictor contract and versions.
    base = panel.spec("test", 1, chunk, seed, identities, settings)
    return dict(
        format=VERSION,
        scope="synthetic",
        part=part,
        seed=natural(seed, 0, 2**32 - 1),
        groups=natural(n, 1, SIZES[part]),
        chunk=natural(chunk, 1, 8),
        arms=list(mission.ARMS),
        models=identities,
        profile=Profile.read().sha256,
        optics={name: digest(optics.lens(name).survey) for name in optics.NAMES},
        settings=asdict(settings),
        versions=base["versions"],
        code=sources(),
    )


def check(raw, n):
    length = TICKS + 1
    shapes = dict(
        qpos=(length, 17),
        pose=(length, 3),
        commands=(TICKS, 2),
        twist=(length, 3),
        rates=(length, 6),
        normal=(length, 6),
        tilt=(length,),
        belly=(length,),
        intended=(length, 3),
        peak=(TICKS, 11),
    )
    if set(shapes) != set(raw):
        raise ValueError("mission replay fields")
    for key, shape in shapes.items():
        item = raw[key]
        if (
            item.shape != (n, len(mission.ARMS), *shape)
            or item.dtype != np.dtype("?" if key == "belly" else "f8")
            or not np.isfinite(item).all()
        ):
            raise ValueError("mission replay array " + key)
    q = raw["qpos"]
    if (
        not (q[:, :, 0] == q[:, :1, 0]).all()
        or not np.array_equal(q[..., :2], raw["pose"][..., :2])
        or np.max(abs(np.linalg.norm(q[..., 3:7], axis=-1) - 1)) > 1e-6
    ):
        raise ValueError("unpaired or invalid positions")
    if np.min(raw["peak"]) < 0 or not np.array_equal(
        raw["peak"][..., -1] > 1.0, raw["belly"][:, :, 1:]
    ):
        raise ValueError("inconsistent force evidence")
    cmd = raw["commands"]
    if np.max(abs(cmd)) > MAX_SPEED + 1e-6 or cmd[:, :, -50:].any():
        raise ValueError("invalid drive or coast")


def stored(root, part):
    if part not in SIZES:
        raise ValueError("unknown mission condition")
    folder = root / part
    r = parse((folder / "recipe.json").read_bytes())
    expected = spec(
        part, r["groups"], r["chunk"], r["seed"], r["models"], Settings(**r["settings"])
    )
    return blocks.Archive(folder, expected, check)


def main():
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("prior", "wheels", "response", "surfaces", "destination"):
        parser.add_argument(key, type=Path)
    parser.add_argument("parts", choices=SIZES, nargs="+")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--count", type=int)
    parser.add_argument("--chunk", type=int, default=4)
    parser.add_argument("--portable", action="store_true")
    parser.add_argument("--verify", action="store_true")
    arg = parser.parse_args()
    suite = Suite.load(
        arg.prior, arg.wheels, arg.response, arg.surfaces, native=not arg.portable
    )
    for part in arg.parts:
        n = SIZES[part] if arg.count is None else arg.count
        recipe = spec(part, n, arg.chunk, arg.seed, suite.identities, suite.settings)
        store = blocks.Archive(arg.destination / part, recipe, check)
        identity = store.publish(
            lambda i: mission.run_scene(recipe, suite, i),
            verify=arg.verify,
            progress=lambda k, t: print(f"{part} {k}/{n} after {t:.02f}s", flush=True),
        )
        print(part, identity, flush=True)


if __name__ == "__main__":
    main()
