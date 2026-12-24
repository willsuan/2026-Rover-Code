"""Build or exactly replay the photometric supervision for two recording sections.

The input array has source measurements and geometry only. The target array
contains bilinear intensity sampled along the *query* epipolar segment. It
is used only by the training loss. The final scorer reprojects continuously.
"""

from __future__ import annotations
import argparse
from io import BytesIO
from pathlib import Path
import time

import cv2 as cv
import numpy as np

from rover_replay.records import canonical, digest, natural, parse, seal
from stereo_quality import matcher
from . import conditions, projection, samples

SEED = 711931
SAMPLES = 1536
OFFSETS = np.linspace(-1, 1, 9, dtype=np.float32)
INPUT = samples.STATIC + samples.MOTION


def pack(**arrays):
    data = BytesIO()
    np.savez(data, **arrays)
    return data.getvalue()


def writes(path, data, verify):
    if verify:
        if path.read_bytes() != data:
            raise ValueError(f"replay mismatch at {path.name}")
    else:
        seal(path, data)


def recipe(split, condition_hash):
    if split not in ("fit", "dev"):
        raise ValueError("image training partition")
    return dict(
        format=1,
        recording=conditions.identity(split),
        condition_hash=condition_hash,
        columns=list(INPUT),
        samples_per_pair=SAMPLES,
        seed=SEED,
        label_locations=OFFSETS.tolist(),
        opencv=cv.__version__,
        numpy=np.__version__,
        code={
            f.name: digest(f.read_bytes())
            for f in map(
                Path,
                (
                    __file__,
                    conditions.__file__,
                    projection.__file__,
                    samples.__file__,
                    matcher.__file__,
                ),
            )
        },
    )


def extract(s, pose, target):
    q = projection.project(s, pose)
    a, k = s.subset(q.visible), q.subset(q.visible)
    x = np.column_stack((a.features, k.motion))
    y = np.column_stack([projection.sample(target, k.at(offset)) for offset in OFFSETS])
    return x, y, a.delta


def check(arrays):
    x = arrays["inputs"]
    y = arrays["targets"]
    d = arrays["analytic"]
    index = arrays["index"]
    if (
        set(arrays) != {"inputs", "targets", "analytic", "index"}
        or x.shape != (len(x), len(INPUT))
        or not len(x)
        or y.shape != (len(x), len(OFFSETS))
        or d.shape != (len(x),)
        or any(a.dtype != np.float32 or not np.isfinite(a).all() for a in (x, y, d))
        or index.ndim != 1
        or len(index) < 2
        or index.dtype != np.int64
        or index[0] != 0
        or index[-1] != len(x)
        or np.any(np.diff(index) < 0)
        or np.any(np.diff(index) > SAMPLES)
        or y.min() < -0.001
        or y.max() > 255.001
        or np.abs(d).max() > 1
    ):
        raise ValueError("photometric arrays")


def build(source, transforms, folder, split, *, verify=False):
    if split not in ("fit", "dev"):
        raise ValueError("image training partition")
    cv.setNumThreads(1)
    rows, signature = conditions.load(source, transforms, split)
    design = recipe(split, signature)
    writes(folder / "recipe.json", canonical(design), verify)
    buckets = []
    offsets = [0]
    start = time.perf_counter()
    for i, (index, f, _, pose, target) in enumerate(
        conditions.windows(source, split, rows), 1
    ):
        if pose is not None:
            rng = np.random.default_rng([SEED, index])
            s = samples.surface(f, sample=SAMPLES, rng=rng)
            buckets.append(extract(s, pose, target.left))
            offsets.append(offsets[-1] + len(buckets[-1][0]))
        else:
            offsets.append(offsets[-1])
        if i % 100 == 0:
            print(
                split,
                f"{i}/{len(rows)}",
                round(time.perf_counter() - start, 2),
                flush=True,
            )
    if not buckets:
        raise ValueError("empty sequence")
    x, y, d = (np.concatenate(a) for a in zip(*buckets, strict=True))
    arrays = dict(
        inputs=x, targets=y, analytic=d, index=np.array(offsets, dtype=np.int64)
    )
    check(arrays)
    raw = pack(**arrays)
    manifest = canonical(
        dict(recipe=design, points=len(x), intervals=len(rows), sha256=digest(raw))
    )
    writes(folder / "points.npz", raw, verify)
    writes(folder / "manifest.json", manifest, verify)
    return digest(manifest)


def read(folder, split):
    raw = (folder / "manifest.json").read_bytes()
    meta = parse(raw)
    expected = recipe(split, meta["recipe"]["condition_hash"])
    design = (folder / "recipe.json").read_bytes()
    if (
        canonical(meta["recipe"]) != design
        or canonical(expected) != design
        or len(expected["condition_hash"]) != 64
    ):
        raise ValueError("photometric recipe")
    blob = (folder / "points.npz").read_bytes()
    if digest(blob) != meta["sha256"]:
        raise ValueError("photometric digest")
    with np.load(BytesIO(blob), allow_pickle=False) as z:
        arrays = dict(z)
    check(arrays)
    bounds = expected["recording"]["bounds"]
    if (
        natural(meta["points"]) != len(arrays["inputs"])
        or natural(meta["intervals"]) != bounds[1] - bounds[0]
        or len(arrays["index"]) != meta["intervals"] + 1
    ):
        raise ValueError("photometric counts")
    return arrays, digest(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("transforms", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("split", nargs="+", choices=("fit", "dev"))
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    for split in a.split:
        print(
            build(a.source, a.transforms, a.output / split, split, verify=a.verify),
            flush=True,
        )


if __name__ == "__main__":
    main()
