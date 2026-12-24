"""Collect fresh simulated drives for a progress monitoring comparison."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np
from corridor_study import panel, models, choice
from rover_replay.records import digest, parse, natural
from study_io import blocks
from trajectory_study import trials
from trajectory_study.simulate import TICKS

SEED = 735821
SIZES = {"test": 384, "lag": 256, "higher": 384, "combined": 512, "changed": 384}
ARMS = ("previous", "rolling", "burst", "learned")


def course(seed, part, index):
    if part != "changed":
        return trials.course(seed, part, index)
    c = trials.course(seed, "combined", index)
    # Held-out mechanical and geometry changes. Preserve each scene's
    # approach direction and requested goal. No change to pose sensor noise.
    rng = np.random.default_rng([seed, 3617, index])
    patches = tuple(
        replace(
            p,
            height=float(rng.uniform(0.072, 0.145)),
            half_length=float(rng.uniform(0.065, min(0.29, p.x - 0.77))),
            half_width=float(rng.uniform(0.10, 0.32)),
            y=float(p.y + rng.uniform(-0.135, 0.135)),
        )
        for p in c.ground.patches
    )
    scene = replace(
        c.ground,
        patches=patches,
        grip=float(rng.uniform(0.18, 0.42)),
        torque_nm=float(rng.uniform(7.0, 14.0)),
        payload_kg=float(rng.uniform(8.0, 24.0)),
        payload_xy=tuple(map(float, rng.uniform([-0.26, -0.20], [0.26, 0.20]))),
    )
    return replace(c, ground=scene)


def spec(part, count, chunk, seed, models, settings):
    if part not in SIZES:
        raise ValueError("progress condition")
    k = panel.spec("test", 1, chunk, seed, models, settings)
    return dict(
        k,
        format="tracking-observations-1",
        part=part,
        groups=natural(count, 1, SIZES[part]),
        arms=list(ARMS),
        harness=digest(Path(__file__).read_bytes()),
        writer=digest(Path(blocks.__file__).read_bytes()),
    )


def validate(raw, n):
    dims = dict(
        poses=(TICKS + 1, 3),
        commands=(TICKS, 2),
        intended=(TICKS + 1, 3),
        end_twist=(10, 3),
        tilt=(TICKS + 1,),
        low=(TICKS + 1,),
        belly=(TICKS + 1,),
        peak=(TICKS, 11),
    )
    if set(raw) != set(dims):
        raise ValueError("monitor fields")
    for key, shape in dims.items():
        v = raw[key]
        if (
            v.shape != (n, len(ARMS), *shape)
            or not np.isfinite(v).all()
            or v.dtype != np.dtype("?" if key in ("low", "belly") else "f8")
        ):
            raise ValueError("monitor trace " + key)
    if (
        raw["peak"].min() < 0
        or not (raw["poses"][:, :, 0] == raw["poses"][:, :1, 0]).all()
    ):
        raise ValueError("force or initial pose")


def scene(recipe, bank, index):
    c = course(recipe["seed"], recipe["part"], index)
    session = f"progress-{recipe['part']}-{recipe['seed']}-{index}"
    data = []
    arms = {}
    first = None
    for k in ARMS:
        run = bank.trial(c, k, session)
        frame = digest(run.initial_image.tobytes())
        if first is not None and first != frame:
            raise ValueError("unpaired exposures")
        first = frame
        arms[k] = dict(
            summary=run.summary(), fingerprint=trials.fingerprint(run.physical)
        )
        data.append(panel.capture(run))
    return dict(index=index, reference=asdict(c.route), first=first, arms=arms), {
        key: np.stack([x[key] for x in data]) for key in data[0]
    }


def source(root, part):
    if part not in SIZES:
        raise ValueError("progress condition")
    folder = root / part
    r = parse((folder / "recipe.json").read_bytes())
    cfg = choice.Settings(**r["settings"])
    expected = spec(part, r["groups"], r["chunk"], r["seed"], r["models"], cfg)
    return blocks.Archive(folder, expected, validate)


def main():
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("prior", "wheels", "response", "surfaces", "destination"):
        p.add_argument(key, type=Path)
    p.add_argument("parts", choices=SIZES, nargs="+")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--count", type=int)
    p.add_argument("--chunk", type=int, default=4)
    p.add_argument("--portable", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    bank = models.Suite.load(
        args.prior, args.wheels, args.response, args.surfaces, native=not args.portable
    )
    for part in args.parts:
        n = SIZES[part] if args.count is None else args.count
        recipe = spec(part, n, args.chunk, args.seed, bank.identities, bank.settings)
        a = blocks.Archive(args.destination / part, recipe, validate)
        key = a.publish(
            lambda i: scene(recipe, bank, i),
            verify=args.verify,
            progress=lambda k, t: print(f"{part} {k}/{n} after {t:.2f}s", flush=True),
        )
        print(part, key, flush=True)


if __name__ == "__main__":
    main()
