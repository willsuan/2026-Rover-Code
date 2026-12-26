"""New paired trials. Never rewrite, relabel or extend the original reserve."""

from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np
from rover_replay.records import digest, canonical, parse, natural
from contact_study import scenarios, replay
from .. import capture, corpus

SEED = 739183
PILOT = 739217
PARTS = {k: capture.COUNTS[k] for k in ("calibration", "test", "lag_grip", "geometry")}


def recipe(part, pilot):
    if part not in PARTS or type(pilot) is not bool:
        raise ValueError("unknown envelope trial")
    return dict(
        version="suspension-draw-1",
        part=part,
        seed=PILOT if pilot else SEED,
        count=32 if pilot else PARTS[part],
        pilot=pilot,
        source=corpus.provenance(),
        producer=digest(Path(__file__).read_bytes()),
    )


def produce(seed, part, i, native=True):
    natural(i, 0, PARTS[part] - 1)
    if seed not in (SEED, PILOT) or seed == capture.SEED or seed == PILOT and i >= 32:
        raise ValueError("unregistered draw")
    case = scenarios.scenario(seed, part, i)
    surface = capture.Surface.draw(case.image_seed)
    rig, snap, sample = capture.history(case, surface)
    trace = replay.roll(rig, snap, case.plans, native=native)
    example = capture.Example(sample, capture.after(rig, case, surface, trace)).check()
    return example.observation | example.outcomes


def chunk(job):
    root, seed, part, start, verify = job
    items = [produce(seed, part, i) for i in range(start, start + corpus.SHARD)]
    data = corpus.validate(
        {k: np.stack([row[k] for row in items]) for k in items[0]}, corpus.SHARD
    )
    blob = corpus.encode(data)
    corpus.write_once(corpus.artifact(root, part, start), blob, verify)
    return dict(first=start, count=corpus.SHARD, sha256=digest(blob))


def generate(root, part, *, workers=1, pilot=False, verify=False):
    details = recipe(part, pilot)
    natural(workers, 1, 8)
    jobs = [
        (root, details["seed"], part, i, verify)
        for i in range(0, details["count"], corpus.SHARD)
    ]
    if workers == 1:
        entries = list(map(chunk, jobs))
    else:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=mp.get_context("spawn")
        ) as executor:
            entries = []
            for i, row in enumerate(executor.map(chunk, jobs), 1):
                entries.append(row)
                if i % 16 == 0:
                    print(part, i * corpus.SHARD, flush=True)
    doc = canonical(dict(recipe=details, records=entries))
    corpus.write_once(root / part / "index.json", doc, verify)
    return digest(doc)


def catalog(root, part, expected, *, pilot=False):
    raw = (root / part / "index.json").read_bytes()
    meta = parse(raw)
    cfg = recipe(part, pilot)
    if digest(raw) != expected or canonical(meta) != raw or meta["recipe"] != cfg:
        raise ValueError("unrecognized trial")
    blocks = meta["records"]
    for first, row in zip(range(0, cfg["count"], corpus.SHARD), blocks, strict=True):
        if row["first"] != first or row["count"] != corpus.SHARD:
            raise ValueError("wrong order")
    return blocks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("parts", nargs="+", choices=tuple(PARTS))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if len(set(a.parts)) != len(a.parts):
        p.error("repeated panel")
    for part in a.parts:
        start = time.perf_counter()
        key = generate(a.out, part, workers=a.workers, pilot=a.pilot, verify=a.verify)
        print("draw", part, key, round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    main()
