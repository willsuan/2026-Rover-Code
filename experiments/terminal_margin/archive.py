"""Build independent matched approach and stationary observation histories."""

from __future__ import annotations
import argparse
from pathlib import Path
import cv2
import numpy as np

from rover_replay.records import digest, parse, natural
from rover_replay import clearance, passage
from study_io import blocks
from corridor_study import choice, models
from clearance_study import inspection
from progress_study import flights
from post_approach import archive as earlier, closeout
from . import approach as A

SEED = 1025923
SIZES = {"test": 256, "combined": 384, "offset": 256, "changed": 320}


def spec(part, n, chunk, seed, identities, settings):
    if part not in SIZES:
        raise ValueError("terminal condition")
    row = earlier.spec("test", 1, chunk, seed, identities, settings)
    root = Path(__file__).resolve().parents[2]
    for obj in (earlier, flights, A, inspection, clearance, closeout, passage):
        x = Path(obj.__file__).resolve()
        row["code"][str(x.relative_to(root))] = digest(x.read_bytes())
    x = Path(__file__).resolve()
    row["code"][str(x.relative_to(root))] = digest(x.read_bytes())
    return dict(
        row,
        part=part,
        groups=natural(n, 1, SIZES[part]),
        arms=list(A.ARMS),
        format="terminal-margin-1",
        wait=A.WAIT,
    )


def validate(raw, n):
    t = A.TOTAL
    shapes = dict(
        qpos=(t + 1, 17),
        pose=(t + 1, 3),
        commands=(t, 2),
        twist=(t + 1, 3),
        rates=(t + 1, 6),
        normal=(t + 1, 6),
        tilt=(t + 1,),
        belly=(t + 1,),
        intended=(t + 1, 3),
        peak=(t, 11),
    )
    if set(raw) != set(shapes):
        raise ValueError("approach observables")
    for key, dims in shapes.items():
        row = raw[key]
        if (
            row.shape != (n, len(A.ARMS), *dims)
            or not np.isfinite(row).all()
            or row.dtype != np.dtype("?" if key == "belly" else "f8")
        ):
            raise ValueError("invalid arm measurement " + key)
    q = raw["qpos"]
    if (
        not (q[:, :, 0] == q[:, :1, 0]).all()
        or not np.array_equal(q[..., :2], raw["pose"][..., :2])
        or np.max(abs(np.linalg.norm(q[..., 3:7], axis=-1) - 1)) > 1.0e-6
    ):
        raise ValueError("inconsistent configuration")
    force = raw["peak"]
    if force.min() < 0 or not np.array_equal(
        force[..., -1] > 1.0, raw["belly"][:, :, 1:]
    ):
        raise ValueError("force mismatch")
    u = raw["commands"]
    path = raw["intended"]
    if (
        abs(u).max() > 0.950001
        or u[:, :, A.TICKS - 50 :].any()
        or not (path[:, :, A.TICKS :] == path[:, :, A.TICKS : A.TICKS + 1]).all()
    ):
        raise ValueError("motion in waiting interval")


def source(root, part):
    if part not in SIZES:
        raise ValueError("terminal partition")
    folder = root / part
    row = parse((folder / "recipe.json").read_bytes())
    expected = spec(
        part,
        row["groups"],
        row["chunk"],
        row["seed"],
        row["models"],
        choice.Settings(**row["settings"]),
    )
    return blocks.Archive(folder, expected, validate)


def main():
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("prior", "wheels", "response", "surfaces", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("parts", choices=SIZES, nargs="+")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--count", type=int)
    p.add_argument("--chunk", type=int, default=4)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    bank = models.Suite.load(a.prior, a.wheels, a.response, a.surfaces)
    for part in a.parts:
        n = SIZES[part] if a.count is None else a.count
        recipe = spec(part, n, a.chunk, a.seed, bank.identities, bank.settings)
        store = blocks.Archive(a.out / part, recipe, validate)
        key = store.publish(
            lambda i: A.scene(recipe, bank, i),
            verify=a.verify,
            progress=lambda t, s: print(f"{part} {t}/{n} in {s:.2f}s", flush=True),
        )
        print(part, key, flush=True)


if __name__ == "__main__":
    main()
