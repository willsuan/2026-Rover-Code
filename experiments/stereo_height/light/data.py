"""Measure another exposure of the same terrain without altering prior archives."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from hazard_map import blocks
from rover_replay.records import canonical, digest

from .. import cache, capture, measure

PARTS = ("fit", "dev", "test", "plain", "weak", "oblique", "plain_oblique", "degraded")
EVAL = PARTS[2:]
MATCHED = {"plain": "test", "weak": "test", "plain_oblique": "oblique"}


def recipe(part, pilot=False):
    if part not in PARTS:
        raise ValueError("lighting partition")
    prior = MATCHED.get(part, part)
    s = capture.recipe(prior, pilot)
    s["part"] = part
    if part not in ("fit", "dev"):
        s["seed"] = 826909 if pilot else 826891
    if part == "weak":
        s["groups"] = capture.recipe("unshaded", pilot)["groups"]
    return dict(
        cache.recipe(s, digest(canonical(s))),
        format="paired-light-1",
        lighting=digest(Path(__file__).read_bytes()),
        group=s["group"],
    )


def expose(spec, index):
    part = spec["part"]

    def render(style):
        return capture.render(dict(spec, part=style), index)

    if part in ("fit", "dev", "plain", "plain_oblique"):
        return render("unshaded")
    if part == "weak":
        a, h = render("test")
        b, y = render("unshaded")
        if not np.array_equal(h, y):
            raise ValueError("different relit layout")
        return np.rint((a.astype("f4") + 3.0 * b.astype("f4")) * 0.25).astype("u1"), h
    return render(part)


def check(d, n):
    capture.check({"pairs": d["pairs"], "height": d["height"]}, n)
    cache.check({k: v for k, v in d.items() if k != "pairs"}, n)


def render(spec, first, n):
    raw, z = zip(*(expose(spec, i) for i in range(first, first + n)))
    p = [measure.read(pair) for pair in raw]
    return dict(
        pairs=np.stack(raw),
        height=np.stack(z),
        features=np.stack([f.patch.channels for f in p]).astype("f2"),
        single=np.stack([f.patch.preview.field for f in p]),
        agreement=np.stack([f.agreement for f in p]).astype("f2"),
        observed=np.array([f.patch.preview.plane is not None for f in p]),
    )


def build(root, part, *, pilot=False, verify=False, progress=None):
    spec = recipe(part, pilot)
    return blocks.build(
        root / part,
        spec,
        lambda first, n, name: render(spec, first, n),
        check,
        verify=verify,
        progress=progress,
    )


def read(root, part, *, pilot=False, arm=None):
    spec = recipe(part, pilot)
    path = root / part
    entries, key = blocks.inventory(path, spec)
    arrays = {
        k: np.empty(shape, kind)
        for k, (shape, kind) in cache.dimensions(spec["groups"]).items()
        if arm is None or k not in ("single", "agreement")
    }
    for e in entries:
        d = blocks.load(path / e["name"], e, check)
        if arm is not None:
            d["features"] = measure.inputs(d["features"], d["agreement"], arm)
        idx = slice(e["first"], e["first"] + e["count"])
        for k, a in arrays.items():
            a[idx] = d[k]
    for a in arrays.values():
        a.flags.writeable = False
    return cache.Data(spec, key, **arrays)


def match(base, other):
    if (
        base.spec["seed"] != other.spec["seed"]
        or base.spec["part"] != MATCHED.get(other.spec["part"], other.spec["part"])
        or not np.array_equal(base.height[: len(other.height)], other.height)
    ):
        raise ValueError("different lighting layouts")


def training(original, lights, part, pilot, arm):
    if part not in ("fit", "dev"):
        raise ValueError("held layouts cannot be used for fitting")
    a = cache.read(original, part, pilot=pilot, arm=arm)
    b = read(lights, part, pilot=pilot, arm=arm)
    match(a, b)
    if len(a.height) != len(b.height):
        raise ValueError("training layout count")
    return a, b


def main():
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("parts", choices=PARTS, nargs="+")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    for part in a.parts:
        print(
            build(
                a.root,
                part,
                pilot=a.pilot,
                verify=a.verify,
                progress=lambda s: print(s, flush=True),
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
