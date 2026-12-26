"""Build or replay a sharded, CPU-only simulation dataset on local disk."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import io
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

from rover_replay.records import canonical, digest, natural, parse, seal
from .capture import COUNTS, LABELS, OBS, SEED, generate

SHARD = 32
FORMAT = "action-latents-camera-1"


def provenance():
    import mujoco

    root = Path(__file__).resolve().parents[2]
    files = {
        "experiments/action_latents": "capture.py render.py corpus.py",
        "experiments/contact_study": "scenarios.py replay.py",
        "experiments/rover_dynamics": "run.py scene.py observations.py episodes.py snapshot.py placeholder.json",
        "experiments/terrain_forecast": "sensor.py fork.py",
        "ros2_ws/src/rover_replay/rover_replay": "ground.py drive.py",
        "tools/contact_sampling": "binding.cpp sampling.hpp",
    }
    return dict(
        numpy=np.__version__,
        mujoco=mujoco.__version__,
        sha256={
            f"{d}/{f}": digest((root / d / f).read_bytes())
            for d, names in files.items()
            for f in names.split()
        },
    )


def artifact(root, part, first):
    return root / part / f"start-{first:05d}.npz"


def encode(batch):
    data = io.BytesIO()
    np.savez_compressed(data, **batch)
    return data.getvalue()


def validate(data, n):
    spec = {**OBS, **LABELS}
    if set(data) != set(spec):
        raise ValueError("unexpected corpus fields")
    for name, (dtype, shape) in spec.items():
        a = data[name]
        if (
            a.shape != (n, *shape)
            or a.dtype != np.dtype(dtype)
            or not np.isfinite(a).all()
        ):
            raise ValueError("invalid corpus data " + name)
    stamps = data["first_ms"]
    if (
        np.any((stamps != 65535) & ((stamps % 2 != 0) | (stamps > 2000)))
        or np.max(abs(data["plans"])) > 1.2
        or np.max(abs(data["past"])) > 1.2
        or np.max(abs(data["gyro"])) > 8
        or np.max(abs(data["encoder"])) > 20
    ):
        raise ValueError("invalid timing or sensor range")
    return data


def decode(blob, n, *, keys=None):
    if len(blob) > 8_000_000:
        raise ValueError("excessive corpus file")
    with np.load(io.BytesIO(blob), allow_pickle=False) as src:
        if keys is None:
            return validate(dict(src), n)
        result = {}
        for k in keys:
            dtype, shape = {**OBS, **LABELS}[k]
            a = src[k]
            if (
                a.shape != (n, *shape)
                or a.dtype != np.dtype(dtype)
                or not np.isfinite(a).all()
            ):
                raise ValueError("invalid field " + k)
            result[k] = a
        return result


def write_once(path, blob, verify):
    if verify:
        if not path.is_file() or path.read_bytes() != blob:
            raise ValueError("replay mismatch " + path.name)
    else:
        seal(path, blob)


def produce(job):
    root, part, start, count, verify, native = job
    path = artifact(root, part, start)
    stamp = path.with_suffix(".json")
    if stamp.is_file() and not verify:
        blob = path.read_bytes()
        decode(blob, count)
    else:
        values = [generate(part, i, native=native) for i in range(start, start + count)]
        arrays = [dict(**row.observation, **row.outcomes) for row in values]
        blob = encode(
            validate({k: np.stack([a[k] for a in arrays]) for k in arrays[0]}, count)
        )
        write_once(path, blob, verify)
    entry = dict(first=start, count=count, sha256=digest(blob))
    write_once(stamp, canonical(entry), verify)
    return entry


def recipe(part, n):
    natural(n, 1, COUNTS[part])
    return dict(
        version=FORMAT,
        part=part,
        groups=n,
        seed=SEED,
        chunk=SHARD,
        provenance=provenance(),
    )


def build(root, part, n, *, workers=1, verify=False, native=True, report=None):
    natural(workers, 1, 32)
    cfg = recipe(part, n)
    write_once(root / part / "recipe.json", canonical(cfg), verify)
    tasks = [
        (root, part, i, min(SHARD, n - i), verify, native) for i in range(0, n, SHARD)
    ]
    start = time.perf_counter()
    entries = []
    pool = (
        ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"))
        if workers > 1
        else None
    )
    try:
        for entry in pool.map(produce, tasks) if pool else map(produce, tasks):
            entries.append(entry)
            if report:
                report(
                    part,
                    entry["first"] + entry["count"],
                    n,
                    round(time.perf_counter() - start, 2),
                )
    finally:
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)
    raw = canonical(dict(recipe=cfg, shards=entries))
    write_once(root / part / "manifest.json", raw, verify)
    return digest(raw)


def catalog(root, part):
    raw = (root / part / "manifest.json").read_bytes()
    manifest = parse(raw)
    cfg = manifest["recipe"]
    n = natural(cfg["groups"], 1, COUNTS[part])
    # Readers may run without MuJoCo. Enforce input/version and bind the exact
    # producer code and environment via the manifest digest carried downstream.
    if (
        cfg["part"] != part
        or cfg["seed"] != SEED
        or cfg["version"] != FORMAT
        or cfg["chunk"] != SHARD
        or canonical(manifest) != raw
        or (root / part / "recipe.json").read_bytes() != canonical(cfg)
    ):
        raise ValueError("unexpected simulation source")
    entries = manifest["shards"]
    for i, entry in zip(range(0, n, SHARD), entries, strict=True):
        if entry["first"] != i or entry["count"] != min(SHARD, n - i):
            raise ValueError("invalid shard order")
    return cfg, entries, digest(raw)


def read(root, part, entry, *, keys=None):
    raw = artifact(root, part, entry["first"]).read_bytes()
    if digest(raw) != entry["sha256"]:
        raise ValueError("changed simulation data")
    return decode(raw, entry["count"], keys=keys)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("parts", nargs="+", choices=tuple(COUNTS))
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--serial-reference", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    for part in a.parts:
        n = COUNTS[part] if a.limit is None else a.limit
        value = build(
            a.root,
            part,
            n,
            workers=a.workers,
            native=not a.serial_reference,
            verify=a.verify,
            report=lambda *args: print(*args, flush=True),
        )
        print(part, value, flush=True)


if __name__ == "__main__":
    main()
