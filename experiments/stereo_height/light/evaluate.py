"""Compare mixed and consistent training under matched and shifted lighting."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from hazard_map import blocks, metrics
from rover_replay.records import canonical, digest, seal

from .. import contrast, evaluate as base, select as original
from . import data, select


class Labels(NamedTuple):
    spec: dict
    height: np.ndarray


COMPARISONS = (
    ("mixed", "agreement"),
    ("mixed", "depth"),
    ("mixed", "mixed_depth"),
    ("mixed_depth", "depth"),
    ("paired", "mixed"),
    ("consistent", "paired"),
    ("consistent", "mixed"),
    ("consistent", "agreement"),
)


def paired(rows, previous=None, samples=4000):
    n = len(rows["mixed"])
    names = list(rows)
    shared = list(rows.values())
    if previous is not None:
        for k in names:
            q = previous[k][:n]
            if not np.array_equal(q[:, [2, 6, 8, 10]], rows[k][:, [2, 6, 8, 10]]):
                raise ValueError("different illumination denominators")
            shared.append(q)
    result = {}
    for metric, rates in contrast.draws(shared, samples):
        for a, b in COMPARISONS:
            result[f"{a}_vs_{b}.{metric}"] = contrast.estimate(
                rates[:, names.index(a)] - rates[:, names.index(b)]
            )
        if previous is not None:
            change = rates[:, : len(names)] - rates[:, len(names) :]
            for j, k in enumerate(names):
                result[f"{k}_vs_lit.{metric}"] = contrast.estimate(change[:, j])
            result[f"gap_change.{metric}"] = contrast.estimate(
                change[:, names.index("mixed")] - change[:, names.index("agreement")]
            )
    return result


def infer(m, d):
    rows = []
    for i in range(0, len(d.height), 8):
        idx = slice(i, i + 8)
        rows.append(m.batch(d.features[idx], d.agreement[idx], d.observed[idx]))
    return tuple(
        np.concatenate([getattr(r, k) for r in rows]) for k in ("raised", "height")
    )


def compare(d, models, previous):
    scores, rows, arrays = {}, {}, {}
    for k, m in models.items():
        raised, height = infer(m, d)
        if raised[~d.observed].any() or height[~d.observed].any():
            raise ValueError("prediction without input")
        scores[k], rows[k] = metrics.score(d.height, d.single[:, 1] > 0, raised, height)
        arrays["metrics_" + k] = rows[k]
        arrays[k] = np.packbits(raised, axis=-1)
    blob = blocks.encode(arrays)
    stat = dict(
        measurement=d.identity,
        n=len(d.height),
        archive=digest(blob),
        support=base.support(d),
        scores=scores,
        differences=paired(rows, previous),
    )
    return stat, blob, rows


def evaluate(lights, folder, prior, out, *, pilot=False, verify=False, progress=None):
    def publish(name, raw):
        if verify:
            if (out / name).read_bytes() != raw:
                raise ValueError("changed lighting result")
        else:
            seal(out / name, raw)

    doc, models, key = select.load(folder, pilot)
    first, controls, first_key = original.load(prior, pilot)
    for part in ("fit", "dev"):
        if (
            first[part] != doc[part][0]
            or blocks.inventory(lights / part, data.recipe(part, pilot))[1]
            != doc[part][1]
        ):
            raise ValueError("different base observations")
    all_models = {k: controls[k] for k in ("depth", "agreement")}
    all_models.update(models)
    saved = {}
    parts = {}
    for part in data.EVAL:
        d = data.read(lights, part, pilot=pilot)
        before = None
        if part in data.MATCHED:
            previous, before = saved[data.MATCHED[part]]
            data.match(previous, d)
        stat, blob, counts = compare(d, all_models, before)
        if part in data.MATCHED.values():
            # Retain only the geometry grid and per-scene scores.
            saved[part] = (Labels(d.spec, d.height), counts)
        publish(part + ".npz", blob)
        parts[part] = stat
        if progress:
            progress(
                str(
                    (
                        part,
                        {
                            k: round(v["iou"]["value"] or 0, 5)
                            for k, v in stat["scores"].items()
                        },
                    )
                )
            )
        del d
    shift = parts["test"]["differences"]["mixed_vs_agreement.iou"]
    result = dict(
        format="lighting-comparison-1",
        scope="synthetic",
        pilot=pilot,
        primary=parts["plain"]["differences"]["mixed_vs_agreement.iou"],
        ordinary_preserved=shift["interval95"] is not None
        and shift["interval95"][0] >= -0.015,
        selection=key,
        reference=first_key,
        parts=parts,
        numpy=np.__version__,
        opencv=cv2.__version__,
        code={
            p.name: digest(p.read_bytes())
            for p in (
                Path(__file__),
                Path(metrics.__file__),
                Path(contrast.__file__),
                Path(select.__file__),
            )
        },
    )
    raw = canonical(result) + b"\n"
    publish("results.json", raw)
    return digest(raw)


def main():
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("lights", "folder", "prior", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    print(evaluate(**vars(p.parse_args()), progress=lambda x: print(x, flush=True)))


if __name__ == "__main__":
    main()
