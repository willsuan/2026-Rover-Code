"""Extract only frame zero. Training and evaluation see identical input precision."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from hazard_map import blocks, corpus, dataset, features, world
from rover_replay.records import digest, parse

from . import project


def recipe(capture, identity):
    base = dataset.recipe(capture, identity)
    base.update(
        format="single-survey-1",
        channels=list(project.CHANNELS),
        processor=digest(Path(__file__).read_bytes()),
        projection=digest(Path(project.__file__).read_bytes()),
    )
    return base


def dimensions(n):
    axes = dataset.dimensions(n)
    del axes["fused"]
    return axes


def check(data, n):
    axes = dimensions(n)
    if set(data) != set(axes):
        raise ValueError("single survey fields")
    for k, (shape, kind) in axes.items():
        a = data[k]
        if a.shape != shape or a.dtype != np.dtype(kind) or not np.isfinite(a).all():
            raise ValueError("single survey data")
    observed = data["single"][:, 1] > 0
    if (
        data["height"].min() < 0
        or data["height"].max() > 0.17
        or not np.array_equal(features.measured(data["features"]), observed)
        or not np.array_equal(data["observed"], observed.any(axis=(1, 2)))
        or np.abs(data["features"]).max() > 4.81
        or np.abs(data["features"][:, project.RAY]).max() > 1
    ):
        raise ValueError("survey values, support or height")


def extract(d):
    views = [project.patch(x[0]) for x in d["frames"]]
    return dict(
        features=np.stack([x.channels for x in views]).astype("f2"),
        height=d["height"],
        single=np.stack([x.preview.field for x in views]),
        observed=np.array([x.preview.plane is not None for x in views]),
    )


def build(source, part, cache, *, verify=False, progress=None):
    capture, entries, identity = corpus.catalog(source, part)
    spec = recipe(capture, identity)

    def process(first, n, name):
        e = entries[first // spec["chunk"]]
        if (e["name"], e["first"], e["count"]) != (name, first, n):
            raise ValueError("different survey order")
        return extract(blocks.load(source / part / name, e, corpus.check))

    return blocks.build(
        cache / part, spec, process, check, verify=verify, progress=progress
    )


def catalog(cache, part):
    if part not in world.PARTS:
        raise ValueError("survey split")
    folder = cache / part
    info = parse((folder / "recipe.json").read_bytes())
    capture = corpus.recipe(info["seed"], part, info["groups"], info["chunk"])
    spec = recipe(capture, info["source"])
    entries, identity = blocks.inventory(folder, spec)
    return spec, entries, identity


def read(cache, part, *, arm=None, baseline=False):
    spec, entries, identity = catalog(cache, part)
    arrays = {
        k: np.empty(shape, dtype)
        for k, (shape, dtype) in dimensions(spec["groups"]).items()
        if baseline or k != "single"
    }
    for e in entries:
        a = blocks.load(cache / part / e["name"], e, check)
        ix = slice(e["first"], e["first"] + e["count"])
        for k in arrays:
            values = a[k]
            if k == "features" and arm is not None:
                values = project.ablate(values, arm)
            arrays[k][ix] = values
    for a in arrays.values():
        a.flags.writeable = False
    return dataset.Data(spec, identity, **arrays)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("parts", nargs="+", choices=world.PARTS)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    for part in a.parts:
        print(
            build(
                a.source,
                part,
                a.cache,
                verify=a.verify,
                progress=lambda x: print(x, flush=True),
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
