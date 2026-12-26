"""Fit a paired static-depth ranker on independent synthetic starts."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import cv2 as cv
import numpy as np
from optical_release.reader import save
from rover_replay.records import canonical, digest
from study_io.blocks import Archive
from . import evidence as E, rank as R, source as G

FORMAT = "static-depth-registration-v1"


def vector(row):
    if (row["fixed"] is None) != (row["moved"] is None) or (row["images"] is None) != (
        row["fixed"] is None
    ):
        raise ValueError("incomplete ranked pair")
    out = np.zeros((2, 2, len(E.NAMES)))
    for i, name in enumerate(("fixed", "moved")):
        data = row[name]
        if data is not None and data["reason"] == "ok":
            out[i] = np.stack(R.vectors(data))
    return dict(support=out)


def repository(folder, b, part, pilot):
    if part not in G.TRAINING:
        raise ValueError("training split required")
    recipe = G.recipe(folder, b, part, pilot)

    def validate(arrays, n):
        if set(arrays) != {"support"}:
            raise ValueError("invalid support keys")
        a = arrays["support"]
        if (
            a.dtype != np.float64
            or a.shape != (n, 2, 2, len(E.NAMES))
            or not np.all((0 <= a) & (a <= 1))
        ):
            raise ValueError("invalid support array")

    return Archive(
        folder / part,
        dict(recipe, format=FORMAT, trainer=digest(Path(__file__).read_bytes())),
        validate,
    )


def dataset(folder, b, part, pilot, fit_only, verify):
    db = repository(folder, b, part, pilot)

    def generate(i):
        row = G.training(part, i, b, pilot)
        return row, vector(row)

    if not fit_only:
        db.publish(
            generate,
            verify=verify,
            progress=lambda n, t: print(
                part, n, db.recipe["groups"], round(t, 1), flush=True
            ),
        )
    rows = []
    for i, (row, arrays) in enumerate(db.read()):
        expected = G.angle(G.scene(part, i, pilot).seed)
        if (
            row["index"] != i
            or row["angle_rad"] != expected
            or not np.array_equal(vector(row)["support"], arrays["support"])
        ):
            raise ValueError("different training row")
        rows.append(row)
    return rows, db.inventory()[1]


def check(records, models):
    metrics = {}
    for name, m in models.items():
        tallies = {}
        for key in ("fixed", "moved"):
            tallies[key] = dict(
                Counter(
                    R.assess(r[key], m)["reason"]
                    if r[key] is not None
                    else "no_capture"
                    for r in records
                )
            )
            tallies["crop_" + key] = dict(
                Counter(
                    R.assess(r[key].get("crop", r[key]), m)["reason"]
                    if r[key] is not None
                    else "no_capture"
                    for r in records
                )
            )
        metrics[name] = tallies
    return dict(
        starts=len(records),
        admitted=sum(1 for _ in R.pairs(records)),
        responses=metrics,
    )


def run(folder, pilot, fit_only, verify):
    readers = G.O.E.Readers.load()
    splits = {}
    archives = {}
    for k in G.TRAINING:
        splits[k], archives[k] = dataset(folder, readers, k, pilot, fit_only, verify)
    models = R.fit(splits["fit"], splits["development"])
    return dict(
        format=FORMAT,
        scope="synthetic",
        approval=False,
        pilot=pilot,
        features=list(E.NAMES),
        sources=G.code(G, E, R),
        algorithm=digest(Path(__file__).read_bytes()),
        archives=archives,
        summary={k: check(v, models) for k, v in splits.items()},
        models=models,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--fit-only", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    doc = run(a.folder, a.pilot, a.fit_only, a.verify)
    print(save(a.output, canonical(doc) + b"\n", a.verify))
    print(doc["summary"]["development"])
    print(doc["models"])


if __name__ == "__main__":
    main()
