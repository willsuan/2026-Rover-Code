"""Freeze the observation transform before fitting a stationary terrain estimator."""

from __future__ import annotations

import argparse
from pathlib import Path
from dataclasses import dataclass
import numpy as np

from rover_replay.records import digest, parse
from terrain_forecast import preview
from . import features, blocks, corpus, world


def recipe(source, identity):
    return dict(
        format="measured-stereo-1",
        scope="synthetic",
        part=source["part"],
        groups=source["groups"],
        chunk=source["chunk"],
        seed=source["seed"],
        channels=list(features.CHANNELS),
        camera=source["inputs"],
        source=identity,
        features=digest(Path(features.__file__).read_bytes()),
        processor=digest(Path(__file__).read_bytes()),
        numpy=np.__version__,
    )


def dimensions(n):
    return dict(
        features=((n, *features.SHAPE), "f2"),
        height=((n, *features.PLAN), "f4"),
        single=((n, *preview.SHAPE), "f4"),
        fused=((n, *preview.SHAPE), "f4"),
        observed=((n,), "?"),
    )


def check(data, n):
    axes = dimensions(n)
    if set(data) != set(axes):
        raise ValueError("measurement fields")
    for k, (shape, kind) in axes.items():
        a = data[k]
        if a.shape != shape or a.dtype != np.dtype(kind) or not np.isfinite(a).all():
            raise ValueError("stationary observation data")
    if (
        data["height"].min() < 0
        or data["height"].max() > 0.17
        or not np.array_equal(
            features.measured(data["features"]), data["fused"][:, 1] > 0
        )
        or not np.array_equal(
            data["observed"], (data["fused"][:, 1] > 0).any(axis=(1, 2))
        )
        or np.abs(data["features"]).max() > 4.81
    ):
        raise ValueError("observation support or height")


def build(source, part, cache, *, verify=False, progress=None):
    capture, entries, identity = corpus.catalog(source, part)
    spec = recipe(capture, identity)

    def process(first, n, name):
        e = entries[first // spec["chunk"]]
        if (e["name"], e["first"], e["count"]) != (name, first, n):
            raise ValueError("different exposure order")
        d = blocks.load(source / part / name, e, corpus.check)
        views = [features.project(x) for x in d["frames"]]
        return dict(
            features=np.stack([x.channels for x in views]).astype("f2"),
            height=d["height"],
            single=np.stack([preview.preview(x[0]).field for x in d["frames"]]),
            fused=np.stack([x.preview.field for x in views]),
            observed=np.array([x.preview.plane is not None for x in views]),
        )

    return blocks.build(
        cache / part, spec, process, check, verify=verify, progress=progress
    )


def catalog(cache, part):
    if part not in world.PARTS:
        raise ValueError("unknown cached part")
    folder = cache / part
    info = parse((folder / "recipe.json").read_bytes())
    capture = corpus.recipe(info["seed"], part, info["groups"], info["chunk"])
    spec = recipe(capture, info["source"])
    entries, identity = blocks.inventory(folder, spec)
    return spec, entries, identity


def context(spec):
    return {
        k: v for k, v in spec.items() if k not in {"part", "groups", "chunk", "source"}
    }


@dataclass(frozen=True)
class Data:
    spec: dict
    identity: str
    features: np.ndarray
    height: np.ndarray
    observed: np.ndarray
    single: np.ndarray | None = None
    fused: np.ndarray | None = None


def read(cache, part, *, baselines=False):
    spec, entries, identity = catalog(cache, part)
    keys = {"features", "height", "observed"}
    if baselines:
        keys.update(("single", "fused"))
    arrays = {
        k: np.empty(shape, kind)
        for k, (shape, kind) in dimensions(spec["groups"]).items()
        if k in keys
    }
    for e in entries:
        a = blocks.load(cache / part / e["name"], e, check)
        ix = slice(e["first"], e["first"] + e["count"])
        for k in keys:
            arrays[k][ix] = a[k]
    for a in arrays.values():
        a.flags.writeable = False
    return Data(spec, identity, **arrays)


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
