"""One cache for all paired depth and photometric training arms."""

from __future__ import annotations
import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from hazard_map import blocks, dataset, features
from rover_replay.records import digest, parse
from single_survey import cache as survey

from . import capture, measure


def recipe(s, key):
    return dict(
        survey.recipe(s, key),
        format="stereo-sweep-1",
        pilot=s["pilot"],
        capture=digest(Path(capture.__file__).read_bytes()),
        measurement=digest(Path(measure.__file__).read_bytes()),
        matcher=digest(Path(measure.matcher.__file__).read_bytes()),
        cache=digest(Path(__file__).read_bytes()),
        opencv=cv2.__version__,
        costs=list(measure.COSTS),
    )


def dimensions(n):
    return dict(
        survey.dimensions(n), agreement=((n, len(measure.COSTS), *features.PLAN), "f2")
    )


def check(data, n):
    survey.check({k: v for k, v in data.items() if k != "agreement"}, n)
    v = data["agreement"]
    if (
        v.shape != dimensions(n)["agreement"][0]
        or v.dtype != np.float16
        or not np.isfinite(v).all()
        or np.abs(v).max() > 1
        or v[:, -1].min() < 0
        or v[~data["observed"]].any()
    ):
        raise ValueError("appearance evidence")


def build(source, root, part, *, pilot=False, verify=False, progress=None):
    s = capture.recipe(part, pilot)
    entries, key = blocks.inventory(source / part, s)
    spec = recipe(s, key)

    def extract(first, n, name):
        e = entries[first // spec["chunk"]]
        if (e["first"], e["count"], e["name"]) != (first, n, name):
            raise ValueError("unmatched camera rows")
        d = blocks.load(source / part / name, e, capture.check)
        yy = [measure.read(x) for x in d["pairs"]]
        return dict(
            features=np.stack([q.patch.channels for q in yy]).astype("f2"),
            single=np.stack([q.patch.preview.field for q in yy]),
            height=d["height"],
            observed=np.array([q.patch.preview.plane is not None for q in yy]),
            agreement=np.stack([q.agreement for q in yy]).astype("f2"),
        )

    return blocks.build(
        root / part, spec, extract, check, verify=verify, progress=progress
    )


def catalog(root, part, pilot):
    s = capture.recipe(part, pilot)
    source = parse((root / part / "recipe.json").read_bytes())["source"]
    spec = recipe(s, source)
    entries, key = blocks.inventory(root / part, spec)
    return spec, entries, key


@dataclass(frozen=True)
class Data(dataset.Data):
    agreement: np.ndarray | None = None


def read(root, part, *, pilot=False, arm=None):
    spec, entries, key = catalog(root, part, pilot)
    arrays = {
        k: np.empty(shape, t)
        for k, (shape, t) in dimensions(spec["groups"]).items()
        if arm is None or k not in ("single", "agreement")
    }
    for e in entries:
        batch = blocks.load(root / part / e["name"], e, check)
        idx = slice(e["first"], e["first"] + e["count"])
        if arm is not None:
            batch["features"] = measure.inputs(
                batch["features"], batch["agreement"], arm
            )
        for k in arrays:
            arrays[k][idx] = batch[k]
    for a in arrays.values():
        a.flags.writeable = False
    return Data(spec, key, **arrays)


def main():
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("parts", choices=capture.SIZES, nargs="+")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    for part in a.parts:
        print(
            build(
                a.source,
                a.root,
                part,
                pilot=a.pilot,
                verify=a.verify,
                progress=lambda x: print(x, flush=True),
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
