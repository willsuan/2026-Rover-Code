"""Draw independent, repeatable contact simulations, never observations for a rover.

An episode consists of 2 s of identification history, a 2 s action plan
and 1 s of zero requests. Commands are held for five 20 ms controller ticks.
The learner may see history observations and the intended actions only.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping
import io

import numpy as np

from rover_replay.records import canonical, digest, natural, parse, seal

from .scene import Scene, Patch, Contact
from .snapshot import REVISION

SPLITS = {
    "fit": 11,
    "dev": 23,
    "calibration": 41,
    "test": 67,
    "reference": 97,
    "lag": 101,
    "slippery": 107,
    "curbs": 113,
    "compound": 131,
}
MATCHED = ("reference", "lag", "slippery", "curbs", "compound")
TICKS = 250
HISTORY = 100
END = 200
BLOCK = 5
LAYOUT = {
    "commands": (TICKS, 2),
    "rates": (TICKS + 1, 6),
    "pose": (TICKS + 1, 3),
    "twist": (TICKS + 1, 3),
    "suspension": (TICKS + 1, 4),
    "normal": (TICKS + 1, 6),
    "tilt": (TICKS + 1,),
    "belly": (TICKS + 1,),
}
VERSION = "mobility-traces-1"


def draw_actions(rng, kind):
    """Include starts, changes, pivots, arcs and stationary history."""
    commands = []
    for section in ("history", "plan"):
        forward = kind == "curbs"
        stop = section == "history" and not forward and rng.random() < 0.18
        segment = []
        constant = rng.random() < 0.25
        while len(segment) < 20:
            if forward:
                v, w = rng.uniform(0.35, 0.9), rng.uniform(-0.12, 0.12)
            else:
                choice = rng.random()
                if choice < 0.13:
                    v, w = 0, 0
                elif choice < 0.30:
                    v, w = 0, rng.uniform(-0.65, 0.65)
                elif choice < 0.47:
                    v, w = rng.uniform(-0.9, 0.9), 0
                else:
                    v, w = rng.uniform(-0.68, 0.86), rng.uniform(-0.51, 0.51)
            length = 20 if constant else int(rng.integers(2, 12))
            sides = np.asarray([v - w, v + w])
            sides = sides / max(1.0, float(max(abs(sides))) / 0.95)
            segment.extend([sides] * length)
        commands.extend(np.zeros((20, 2)) if stop else segment[:20])
    commands.extend([(0.0, 0.0)] * 10)
    return np.asarray(commands, dtype=np.float32).repeat(BLOCK, axis=0)


@dataclass(frozen=True)
class Draw:
    scene: Scene
    motor: dict
    actions: np.ndarray

    def metadata(self, index):
        return dict(index=index, scene=asdict(self.scene), motor=self.motor)


def draw(seed, split, index, *, step_ms=2):
    natural(seed, 0, 2**32 - 1)
    natural(index, 0, 2**32 - 1)
    if split not in SPLITS:
        raise ValueError("unknown partition")
    # Stress variants share the same underlying uniform draws. No vehicle,
    # action or surface seed is shared with fit, dev, calibration or test.
    matched = split in MATCHED
    domain = SPLITS["reference" if matched else split]
    base = np.random.SeedSequence([seed, domain, index])
    vehicle, terrain, commands = map(np.random.default_rng, base.spawn(3))
    slow = split in ("lag", "compound")
    loose = split in ("slippery", "compound")
    curbs = split in ("curbs", "compound")
    delay = (6, 10) if slow else (0, 5)
    lag = (0.21, 0.33) if slow else (0.035, 0.17)
    friction = (0.12, 0.225) if loose else (0.27, 1.10)
    bound = (0.08, 0.125) if curbs else (0.018, 0.068)

    def pair(a, b):
        return tuple(map(float, vehicle.uniform(a, b, 2)))

    motor = dict(
        delay=tuple(map(int, vehicle.uniform(*delay, size=2))),
        response_s=pair(*lag),
        gain=tuple(map(float, vehicle.uniform(0.93, 1.07, 4))),
    )
    patches = []
    # Avoid implying a visible curb by the sampling policy alone.
    approach = matched or commands.random() < 0.35
    if matched or terrain.random() < 0.43:
        side = int(terrain.choice([-1, 1]))
        for j in range(1 + int(terrain.random() < 0.4)):
            patches.append(
                Patch(
                    terrain.uniform(1.12, 1.48) + j * 0.84,
                    side * (-1) ** j * terrain.uniform(0.32, 0.60),
                    terrain.uniform(*bound),
                    terrain.uniform(0.10, 0.25),
                    terrain.uniform(0.18, 0.34),
                    terrain.uniform(*friction),
                )
            )
    recipe = int(terrain.choice(3, p=[0.55, 0.25, 0.20]))
    contact = Contact(0.045, 0.34, 0.34, 0.075) if recipe == 1 else Contact()
    scene = Scene(
        step_ms=step_ms,
        grip=terrain.uniform(*friction),
        torque_nm=vehicle.uniform(7.0, 16.0),
        velocity_gain=vehicle.uniform(2.8, 6.0),
        payload_kg=vehicle.uniform(0, 14),
        payload_xy=pair(-0.20, 0.20),
        patches=tuple(patches),
        contact=contact,
        wheel="sphere" if recipe == 2 else "cylinder",
    )
    return Draw(
        scene, motor, draw_actions(commands, "curbs" if approach else "nominal")
    )


def simulate(item):
    from .run import Motor, Rig

    rig = Rig(item.scene, Motor(**item.motor))
    return rig.run(item.actions)


def produce(seed, split, offset, count):
    natural(count, 1, 512)
    natural(offset, 0, 2**32 - 1)
    rows = []
    arrays = {k: np.empty((count, *shape), dtype="<f4") for k, shape in LAYOUT.items()}
    for b in range(count):
        i = offset + b
        item = draw(seed, split, i)
        try:
            trace = simulate(item)
        except (RuntimeError, ValueError) as error:
            raise RuntimeError(f"invalid {split} episode {i}") from error
        for k in arrays:
            arrays[k][b] = getattr(trace, k)
        rows.append(item.metadata(i))
    validate(arrays)
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue(), rows


def validate(arrays: Mapping):
    if set(arrays) != set(LAYOUT):
        raise ValueError("trace schema")
    n = len(arrays["commands"])
    if n < 1 or any(
        v.dtype != np.dtype("<f4")
        or v.shape != (n, *LAYOUT[k])
        or not np.isfinite(v).all()
        for k, v in arrays.items()
    ):
        raise ValueError("trace shape or data")
    q = arrays["commands"]
    if (
        np.max(abs(q)) > 1.2
        or not np.all(q[:, END:] == 0)
        or not np.all(q.reshape(n, -1, BLOCK, 2) == q[:, ::BLOCK, None, :])
    ):
        raise ValueError("unexpected request timing")
    if (
        not np.isin(arrays["belly"], [0, 1]).all()
        or (arrays["tilt"] < 0).any()
        or (arrays["normal"] < -0.001).any()
    ):
        raise ValueError("invalid force or attitude")


def chunk_bytes(folder, item):
    basename = f"episode-{item['offset']:07d}.npz"
    raw = (folder / basename).read_bytes()
    if digest(raw) != item["sha256"]:
        raise ValueError("trace archive checksum")
    return raw


def load_chunk(folder, item):
    raw = chunk_bytes(Path(folder), item)
    with np.load(io.BytesIO(raw), allow_pickle=False) as npz:
        arrays = {k: npz[k] for k in npz}
    validate(arrays)
    if len(arrays["commands"]) != item["count"]:
        raise ValueError("episode count")
    return arrays


def check_entry(folder, recipe, offset, count):
    raw = (folder / f"episode-{offset:07d}.json").read_bytes()
    row = parse(raw)
    if (
        set(row) != {"recipe", "offset", "count", "draws", "sha256"}
        or row["recipe"] != recipe
    ):
        raise ValueError("episode identity")
    if (row["offset"], row["count"]) != (offset, count) or len(row["draws"]) != count:
        raise ValueError("episode range")
    chunk_bytes(folder, row)
    for i, meta in enumerate(row["draws"], offset):
        if meta.get("index") != i:
            raise ValueError("episode ordering")
    return dict(offset=offset, count=count, sha256=row["sha256"], metadata=digest(raw))


def build(folder, *, seed, split, count, shard=64, verify=False, progress=None):
    import mujoco as mj

    natural(seed, 0, 2**32 - 1)
    natural(count, 1, 200000)
    natural(shard, 1, 512)
    if split not in SPLITS:
        raise ValueError("unknown partition")
    folder = Path(folder)
    recipe = dict(
        format=VERSION,
        seed=seed,
        partition=split,
        episodes=count,
        chunk=shard,
        revision=REVISION,
        generator={
            f: digest(Path(__file__).with_name(f).read_bytes())
            for f in (
                "scene.py",
                "run.py",
                "episodes.py",
                "snapshot.py",
                "placeholder.json",
            )
        },
        numpy=np.__version__,
        simulator=mj.mj_versionString(),
        scope="synthetic",
    )
    spec = canonical(recipe) + b"\n"
    if verify:
        if (folder / "recipe.json").read_bytes() != spec:
            raise ValueError("different generation recipe")
    else:
        seal(folder / "recipe.json", spec)
    chunks = []
    for offset in range(0, count, shard):
        n = min(shard, count - offset)
        path = folder / f"episode-{offset:07d}.json"
        if verify or not path.exists():
            raw, rows = produce(seed, split, offset, n)
            row = (
                canonical(
                    dict(
                        recipe=recipe,
                        offset=offset,
                        count=n,
                        draws=rows,
                        sha256=digest(raw),
                    )
                )
                + b"\n"
            )
            if verify:
                if path.read_bytes() != row:
                    raise ValueError("simulation replay mismatch")
            else:
                seal(path.with_suffix(".npz"), raw)
                seal(path, row)
        chunks.append(check_entry(folder, recipe, offset, n))
        if progress:
            progress(split, offset + n, count)
    manifest = canonical(dict(recipe=recipe, chunks=chunks)) + b"\n"
    if verify:
        if (folder / "manifest.json").read_bytes() != manifest:
            raise ValueError("corpus replay mismatch")
    else:
        seal(folder / "manifest.json", manifest)
    return digest(manifest)


def inventory(folder, split):
    """Only a sealed complete sequence is loadable."""
    folder = Path(folder)
    raw = (folder / "manifest.json").read_bytes()
    data = parse(raw)
    r = data["recipe"]
    if (
        r["format"] != VERSION
        or r["scope"] != "synthetic"
        or r["revision"] != REVISION
        or r["partition"] != split
        or split not in SPLITS
        or (folder / "recipe.json").read_bytes() != canonical(r) + b"\n"
    ):
        raise ValueError("wrong corpus identity")
    count = natural(r["episodes"], 1, 200000)
    size = natural(r["chunk"], 1, 512)
    actual = [
        check_entry(folder, r, i, min(size, count - i)) for i in range(0, count, size)
    ]
    if data["chunks"] != actual:
        raise ValueError("corpus index")
    return r, actual, digest(raw)


def main():
    import argparse
    import time

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("split", choices=sorted(SPLITS))
    p.add_argument("count", type=int)
    p.add_argument("--seed", type=int, default=83771)
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    start = time.monotonic()

    def progress(split, done, total):
        print(
            f"{split} {done}/{total} after {time.monotonic() - start:.1f}s", flush=True
        )

    print(
        build(
            a.folder,
            seed=a.seed,
            split=a.split,
            count=a.count,
            shard=a.chunk,
            verify=a.verify,
            progress=progress,
        )
    )


if __name__ == "__main__":
    main()
