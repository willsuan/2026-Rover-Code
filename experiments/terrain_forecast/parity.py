"""Recompute every stereo projection and compare native samples to the data cache."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, seal
from .corpus import groups
from .dataset import load
from .evaluate import lineage
from .native import Native
from .preview import preview


def check_split(corpus, cache, split, backend, progress=None):
    data = load(cache, split)
    max_plane = max_height = max_weight = max_sample = 0.0
    rejected = rows = frames = nonzero = 0
    for batch in groups(corpus, split):
        for views in batch["disparity"]:
            for image in views:
                plans = slice(rows, rows + data.plans)
                original = preview(image)
                projected = backend.project(image)
                if (
                    original.reason != projected.reason
                    or original.points != projected.points
                    or (original.plane is None) != (projected.plane is None)
                    or not np.all(data.x.observed[plans] == (not projected.reason))
                    or not np.isfinite(projected.field).all()
                    or not np.array_equal(original.field[1] > 0, projected.field[1] > 0)
                ):
                    raise ValueError(
                        f"{split} frame {frames}: incompatible observation"
                    )
                if projected.plane is not None:
                    plane_error = float(
                        np.max(abs(np.subtract(projected.plane, original.plane)))
                    )
                    if not np.isfinite(plane_error):
                        raise ValueError("non-finite ground plane")
                    max_plane = max(max_plane, plane_error)
                else:
                    rejected += 1
                diff = abs(original.field - projected.field)
                max_height = max(max_height, float(diff[0].max()))
                max_weight = max(max_weight, float(diff[1].max()))
                points = backend.sample(projected.field[None], data.x.baseline[plans])
                expected = data.x.sensors[plans]
                if not np.isfinite(points).all() or not np.array_equal(
                    points[..., 1] > 0, expected[..., 1] > 0
                ):
                    raise ValueError(f"{split} frame {frames}: track support changed")
                max_sample = max(max_sample, float(np.max(abs(points - expected))))
                if (
                    max_plane > 1e-8
                    or max_height > 1e-6
                    or max_weight > 1e-7
                    or max_sample > 1e-6
                ):
                    raise ValueError(f"{split} frame {frames}: terrain or sample drift")
                nonzero += int((points[..., 1] > 0).sum())
                rows += data.plans
                frames += 1
        if progress:
            progress(split, frames, data.groups * 3)
    if rows != len(data.path):
        raise ValueError("incomplete track comparison")
    return dict(
        frames=frames,
        paths=rows,
        rejected=rejected,
        samples=rows * 20 * 6 * 5 * 3,
        observed=nonzero,
        plane_max_abs=max_plane,
        height_max_abs_m=max_height,
        weight_max_abs=max_weight,
        samples_max_abs=max_sample,
        manifest=data.fingerprint,
    )


def run(corpus, cache, splits, progress=None):
    if not splits or len(set(splits)) != len(splits):
        raise ValueError("distinct partitions required")
    base, _ = lineage(corpus, cache, splits)
    backend = Native()
    results = {s: check_split(corpus, cache, s, backend, progress) for s in splits}
    return dict(scope="synthetic-geometry-parity", motion=base, results=results)


def main():
    from .fork import SPLITS

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("splits", nargs="+", choices=tuple(SPLITS))
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()

    def progress(split, done, total):
        if done % 3072 == 0 or done == total:
            print(f"{split} {done}/{total}", flush=True)

    result = run(a.corpus, a.cache, a.splits, progress)
    blob = canonical(result) + b"\n"
    if a.verify:
        if a.output.read_bytes() != blob:
            raise ValueError("parity report has changed")
    else:
        seal(a.output, blob)
    print(blob.decode().strip())


if __name__ == "__main__":
    main()
