"""Preserve baseline, wide and vetoed estimates for each of four matched textures."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rover_replay.records import digest
from study_io import blocks, opencv
from .. import scene
from . import cache, patterns, stress, data, model, compete, wide, observer

PARTS = 2


def save(x, reader):
    original = stress.one(x, reader)
    reason = original["reason"]
    if not reason:
        result = compete.decide(cache.observations(x))
        reason = result.reason
        if reason not in ("", "local_support"):
            raise ValueError("different wide decision")
    return dict(original, retained_reason=reason)


def validate(x, n):
    if (
        set(x) != {"truth"}
        or x["truth"].shape != (n, 2)
        or x["truth"].dtype != np.float64
        or not np.isfinite(x["truth"]).all()
    ):
        raise ValueError("invalid endpoint label")


def store(root, part, reader, pilot=False):
    if type(part) is not int or not 0 <= part < PARTS:
        raise ValueError("unexpected texture split")
    n = 4 if pilot else patterns.SIZE // PARTS
    recipe = dict(
        format="competing-peaks-1",
        scope="synthetic",
        pilot=pilot,
        groups=n,
        chunk=4 if pilot else 16,
        part=part,
        seed=patterns.PILOT if pilot else patterns.SEED,
        first=n * part,
        selection=reader.key,
        versions=cache.identity(),
        experiment=digest(Path(__file__).read_bytes()),
        source={
            m.__name__: digest(Path(m.__file__).read_bytes())
            for m in (
                patterns,
                stress,
                data,
                compete,
                wide,
                observer,
                scene,
                scene.R,
                scene.E,
            )
        },
    )
    return blocks.Archive(root / str(part), recipe, validate)


def produce(recipe, reader, i):
    index = i + recipe["first"]
    rows = patterns.acquire(recipe["seed"], index)
    views = {k: save(x, reader) for k, x in rows.items()}
    start, end = map(int, rows["gravel"]["index"])
    return dict(
        index=i, draw=index, anchor=start, returned=end, appearances=views
    ), dict(truth=rows["gravel"]["truth"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("weights", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("part", type=int, choices=range(PARTS))
    for k in ("pilot", "verify"):
        p.add_argument("--" + k, action="store_true")
    a = p.parse_args()
    opencv.serial()
    reader = model.Model.load(a.weights, pilot=a.pilot)
    archive = store(a.root, a.part, reader, a.pilot)
    print(
        archive.publish(
            lambda i: produce(archive.recipe, reader, i),
            verify=a.verify,
            progress=lambda n, t: print(n, round(t, 2), flush=True),
        )
    )
    opencv.verify()


if __name__ == "__main__":
    main()
