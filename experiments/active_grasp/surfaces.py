"""Check completed nine-frame estimates against synthetic pre-noise surfaces.

Run as an isolated diagnostic. Record clean renderer rays only after every
estimate has been fixed and verify the noisy readout is unchanged.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np
from grasp_revisit import recording as R, trial as T
from grip_search.archive import Small
from near_surface import archive as earlier
from rover_replay.records import canonical, digest
from . import bundles, calibrate, rays, summary


METHODS = ("temporal", *rays.KERNELS, "learned")
CONDITIONS = ("nominal", "pattern", "neutral_rgb")
REGIONS = ("all", "block_top", "nearby_table")
COUNT = 144


def estimate(view, z, guides, model):
    q = rays.observe(z, view.image.focal, view.rig)
    shared = q.valid & np.isfinite(view.image.depth)
    original = q.origin * (1 - view.image.depth / q.floor)
    data = {}
    for name in CONDITIONS:
        f = rays.features(q, guides[name])
        y = [original] + [q.height(f.estimate(k, model)) for k in METHODS[1:]]
        data[name] = np.stack(y)
        if not np.array_equal(data[name][:4], data["nominal"][:4], equal_nan=True):
            raise ValueError("color changed a depth-only comparator")
    return q, shared, data


def noiseless(item, camera, rgb, z):
    depths = []
    original = T.scene._readout

    def capture(color, clean, *args):
        depths.append(clean.copy())
        return original(color, clean, *args)

    with patch.object(T.scene, "_readout", capture):
        args = dict(look=T.head_data.LOOKS[camera], count=1, sample=1 + 8 * camera)
        frames, _ = T.scene.sequence(
            item.seed, item.label, item.style, barriers=item.obstacles(), **args
        )
        T.scene.sequence(item.seed, item.label, item.style, barriers=(), **args)
    if (
        len(depths) != 2
        or not np.array_equal(frames[0].rgb, rgb)
        or not np.array_equal(frames[0].depth, z, equal_nan=True)
        or np.any(depths[0] > depths[1] + 1.0e-9)
    ):
        raise ValueError("changed synthetic exposure or inconsistent z buffer")
    return depths


def regions(q, blocked, absent, height):
    truth = q.origin * (1.0 - blocked / q.floor)
    observed = blocked + 1.0e-6 < absent
    top = observed & (np.abs(truth - height) < 1.0e-6)
    halo = cv.dilate(observed.astype(np.uint8), np.ones((9, 9), np.uint8))
    table = (halo > 0) & ~observed & (np.abs(truth) < 1.0e-6)
    return truth, dict(all=np.ones_like(top), block_top=top, nearby_table=table)


def case(index, model, *, pilot=False):
    item = Small((1285120000 if pilot else 1285100000) + index, "low", "holes")
    spec, rgb, z = calibrate.unpack(item)
    record = R.prepare(spec, rgb, z)
    pattern = earlier.pattern(rgb, item.seed)
    fitted = [
        estimate(
            view,
            z[i],
            dict(
                nominal=rgb[i],
                pattern=pattern[i],
                neutral_rgb=np.full_like(rgb[i], 127),
            ),
            model,
        )
        for i, view in enumerate(record.final)
    ]
    # Only the scoring side can query the clean surface or true obstacle height.
    counts = {k: [0, 0] for k in REGIONS}
    total = np.zeros((len(CONDITIONS), len(REGIONS), len(METHODS), 3))
    for i, (q, mask, data) in enumerate(fitted):
        a, b = noiseless(item, i, rgb[i, 0], z[i, 0])
        truth, areas = regions(q, a, b, item.obstacles()[0][-1])
        for j, key in enumerate(REGIONS):
            keep = areas[key] & mask
            counts[key][0] += int(areas[key].sum())
            counts[key][1] += int(keep.sum())
            for k, condition in enumerate(CONDITIONS):
                values = data[condition][:, keep]
                delta = (values - truth[keep]) * 1000.0
                total[k, j, :, 0] += (delta * delta).sum(1)
                total[k, j, :, 1] += delta.sum(1)
                total[k, j, :, 2] += (values >= 0.004).sum(1)
    if not np.isfinite(total).all() or counts["all"][1] < 10000:
        raise ValueError("missing surface data")
    return dict(
        seed=item.seed,
        counts=counts,
        total=total.tolist(),
        input=digest(canonical(spec)),
    )


def describe(rows):
    totals = np.array([r["total"] for r in rows])
    overview = {}
    for j, region in enumerate(REGIONS):
        n = np.array([r["counts"][region] for r in rows])
        present = n[:, 1] > 0
        if not present.any():
            raise ValueError("no visible " + region)
        normalized = totals[present, :, j] / n[present, None, 1, None, None]
        comparisons = {}
        for k, condition in enumerate(CONDITIONS):
            mean = normalized[:, k].mean(axis=0)
            comparisons[condition] = dict(
                methods={
                    name: dict(mse_mm2=float(x), bias_mm=float(y), above_4mm=float(z))
                    for name, (x, y, z) in zip(METHODS, mean, strict=True)
                },
                learned_minus_control_mm2={
                    name: summary.estimate(
                        normalized[:, k, -1, 0] - normalized[:, k, i, 0], percent=False
                    )
                    for i, name in enumerate(METHODS[:-1])
                },
            )
        overview[region] = dict(
            scenes=int(present.sum()),
            visible=int(n[:, 0].sum()),
            matched=int(n[:, 1].sum()),
            conditions=comparisons,
        )
    return overview


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    b = bundles.load()
    cv.setNumThreads(0)
    rows = []
    for i in range(6 if a.pilot else COUNT):
        rows.append(case(i, b.model, pilot=a.pilot))
        if (i + 1) % 12 == 0:
            print(i + 1, flush=True)
    doc = dict(
        format="clean-renderer-range-comparison-v1",
        scope="synthetic",
        pilot=a.pilot,
        approval=False,
        readers=bundles.KEY,
        conditions=list(CONDITIONS),
        regions=list(REGIONS),
        methods=list(METHODS),
        totals=["squared_mm", "signed_mm", "above_4mm"],
        code=digest(Path(__file__).read_bytes()),
        renderer=digest(Path(T.scene.__file__).read_bytes()),
        rows=rows,
        summary=describe(rows),
    )
    for region, result in doc["summary"].items():
        print(region, result["matched"], result["conditions"]["nominal"]["methods"])
    print(R.save(a.output, canonical(doc) + b"\n", a.verify))


if __name__ == "__main__":
    main()
