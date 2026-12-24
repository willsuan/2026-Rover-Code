"""Generate compact matched terrain rollouts with independently replayable groups."""

from __future__ import annotations

import argparse
import io
from pathlib import Path
import time

import numpy as np

from rover_replay.records import canonical, digest, natural, parse, seal
from rover_dynamics.snapshot import REVISION

from .fork import BRANCHES, SPLITS, STEERING, generate, trial_arrays
from .sensor import SHAPE

FORMAT = "paired-terrain-1"


def plan_count(split):
    if split not in SPLITS:
        raise ValueError("unknown split")
    return len(STEERING) if split in ("ranking", "combined") else 1


def expected(split):
    p = plan_count(split)
    k = len(BRANCHES)
    return dict(
        past=(20, 2),
        encoder=(20, 6),
        gyro=(20,),
        plans=(p, 20, 2),
        disparity=(k, *SHAPE),
        path=(k, p, 20, 3),
        tilt=(k, p, 20),
        touch=(k, p, 20),
        load=(k, p, 20),
    )


def check(batch, split, count):
    dims = expected(split)
    if sorted(batch) != sorted(dims):
        raise ValueError("terrain fields")
    for k, v in batch.items():
        kind = "<u2" if k == "disparity" else "<f4"
        if (
            v.shape != (count, *dims[k])
            or v.dtype != np.dtype(kind)
            or not np.isfinite(v).all()
        ):
            raise ValueError("terrain axes or values")
    if (
        max(abs(batch["plans"]).max(), abs(batch["past"]).max()) > 1.2
        or not np.isin(batch["touch"], (0, 1)).all()
        or np.min(batch["tilt"]) < 0
    ):
        raise ValueError("terrain trace values")


def draw_chunk(recipe, start, count):
    runs = []
    for i in range(start, start + count):
        try:
            runs.append(trial_arrays(generate(recipe["seed"], recipe["split"], i)))
        except (ValueError, RuntimeError) as error:
            raise RuntimeError(f"terrain group {i}") from error
    batch = {k: np.stack([row[k] for row in runs]) for k in runs[0]}
    check(batch, recipe["split"], count)
    stream = io.BytesIO()
    np.savez_compressed(stream, **batch)
    return stream.getvalue()


def specification(seed, split, size, block):
    import mujoco as mj
    from rover_dynamics import scene
    from rover_replay import ground

    core = Path(scene.__file__).parent
    here = Path(__file__).parent
    sources = [here / k for k in ("sensor.py", "fork.py", "corpus.py")]
    sources.extend(
        core / k
        for k in (
            "scene.py",
            "run.py",
            "snapshot.py",
            "episodes.py",
            "observations.py",
            "placeholder.json",
        )
    )
    sources.append(Path(ground.__file__))
    return dict(
        format=FORMAT,
        scope="synthetic",
        revision=REVISION,
        seed=natural(seed, 0, 2**32 - 1),
        split=split,
        groups=natural(size, 1, 50000),
        chunk=natural(block, 1, 128),
        variants=list(BRANCHES),
        plans=plan_count(split),
        source={p.name: digest(p.read_bytes()) for p in sources},
        simulator=mj.mj_versionString(),
        numpy=np.__version__,
    )


def chunks(recipe):
    n = natural(recipe["groups"], 1, 50000)
    step = natural(recipe["chunk"], 1, 128)
    for start in range(0, n, step):
        yield start, min(n - start, step), f"group-{start:06d}.npz"


def build(root, seed, split, size, *, block=32, verify=False, progress=None):
    folder = Path(root) / split
    spec = specification(seed, split, size, block)
    recipe = canonical(spec) + b"\n"

    def publish(path, raw):
        if verify:
            if path.read_bytes() != raw:
                raise ValueError(f"mismatch in {path.name}")
        else:
            seal(path, raw)

    publish(folder / "recipe.json", recipe)
    parts = []
    for start, count, name in chunks(spec):
        path = folder / name
        entry = path.with_suffix(".json")
        if verify or not entry.exists():
            raw = draw_chunk(spec, start, count)
            row = dict(first=start, count=count, name=name, sha256=digest(raw))
            publish(path, raw)
            publish(entry, canonical(row) + b"\n")
        else:
            row = parse(entry.read_bytes())
            if row != dict(
                first=start, count=count, name=name, sha256=digest(path.read_bytes())
            ):
                raise ValueError("existing group differs")
        parts.append(row)
        if progress:
            progress(start + count, size)
    index = canonical(dict(recipe=spec, parts=parts)) + b"\n"
    publish(folder / "manifest.json", index)
    return digest(index)


def catalog(root, split):
    folder = Path(root) / split
    raw = (folder / "manifest.json").read_bytes()
    content = parse(raw)
    r = content["recipe"]
    if (
        r["format"] != FORMAT
        or r["revision"] != REVISION
        or r["scope"] != "synthetic"
        or r["split"] != split
        or r["variants"] != list(BRANCHES)
        or r["plans"] != plan_count(split)
        or (folder / "recipe.json").read_bytes() != canonical(r) + b"\n"
    ):
        raise ValueError("terrain corpus identity")
    for (start, count, name), entry in zip(chunks(r), content["parts"], strict=True):
        if entry["first"] != start or entry["count"] != count or entry["name"] != name:
            raise ValueError("terrain index")
    return r, content["parts"], digest(raw)


def read(folder, part, split):
    raw = (folder / part["name"]).read_bytes()
    if digest(raw) != part["sha256"]:
        raise ValueError("terrain shard checksum")
    with np.load(io.BytesIO(raw), allow_pickle=False) as loaded:
        arrays = {k: loaded[k] for k in loaded}
    check(arrays, split, part["count"])
    return arrays


def groups(root, split):
    _, index, _ = catalog(root, split)
    for part in index:
        yield read(Path(root) / split, part, split)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=sorted(SPLITS))
    p.add_argument("groups", type=int)
    p.add_argument("--seed", type=int, default=71147)
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    start = time.monotonic()

    def progress(done, total):
        print(
            f"{a.split} {done}/{total} after {time.monotonic() - start:.1f}s",
            flush=True,
        )

    print(
        build(
            a.root,
            a.seed,
            a.split,
            a.groups,
            block=a.chunk,
            verify=a.verify,
            progress=progress,
        )
    )


if __name__ == "__main__":
    main()
