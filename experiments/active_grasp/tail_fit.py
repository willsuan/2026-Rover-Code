"""Fit a tool-specific center offset and calibrate its axial uncertainty.

This is the only fit for the placement experiment. Synthetic object centers
are supervision for this step and evaluation data for the mechanical trial.
They do not enter the capture reader.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
import cv2 as cv
import numpy as np

from grasp_revisit import recording as R, trial as T
from rover_replay.records import canonical, digest, parse
from . import archive, bundles, calibrate, confirm, precise, tail

PARTS = ("small0", "mixed", "stress", "solid", "small1", "mixed")


def item(i, seed):
    part = PARTS[i % len(PARTS)]
    j = i // len(PARTS)
    if part == "mixed":
        j = 2 * j + int(i % len(PARTS) == len(PARTS) - 1)
    return replace(archive.fixture(part, j), seed=seed)


def label(scene, pick):
    truth = T.scene.make(scene.seed, scene.label, scene.style)[1]
    source, _ = T.guard_trial.locate(
        T.scene.calibration(scene.seed, scene.style), truth.center, truth.axis
    )
    delta = np.subtract(source[:2], pick.anchor.point[:2])
    return float(delta @ precise.axis(pick.chosen.angle))


def observe(scene, b, cut):
    spec, rgb, z = calibrate.unpack(scene)
    d, views = precise.prior(spec, rgb, z, b, cut)
    example = dict(input=digest(canonical(spec)), frames=d.frames, proposed=d.proposed)
    if d.proposed:
        eyes = tail.observe(*views, d.choice.pick, b.model)
        example.update(eyes=eyes, reference_m=label(scene, d.choice.pick))
    return example


def residuals(name, rows):
    for row in rows:
        if row["proposed"] and row["eyes"][name] is not None:
            a, b = row["eyes"][name]
            yield row["reference_m"] - 0.5 * (a + b), 0.5 * abs(a - b)


def fit(training, calibration, pilot=False):
    offsets = {}
    coverage = {}
    for k in tail.METHODS:
        train = list(residuals(k, training))
        cal = list(residuals(k, calibration))
        if len(train) < (5 if pilot else 50) or len(cal) < (8 if pilot else 72):
            raise ValueError("insufficient observed tools")
        translation = float(np.median([t for t, _ in train]))
        errors = sorted(max(0.0, abs(t - translation) - spread) for t, spread in cal)
        # Conservative order statistic for a nominal 95% axial interval.
        rank = min(len(cal), (95 * (len(cal) + 1) + 99) // 100)
        offsets[k] = tail.Offset(translation, errors[rank - 1])
        if (k == "anchor" and abs(translation) > 0.035) or (
            k != "anchor" and not 0.08 < translation < 0.135
        ):
            raise ValueError("offset incompatible with nominal handle")
        coverage[k] = dict(fit=len(train), calibration=len(cal), rank=rank)
    return offsets, coverage


def identity(key, pilot):
    return dict(
        format="paired-handle-offsets-v1",
        scope="synthetic",
        pilot=pilot,
        start=1282020000 if pilot else 1282000000,
        counts=[24, 36] if pilot else [168, 240],
        readers=bundles.KEY,
        confirmation=key,
        recipe={
            m.__name__: digest(Path(m.__file__).read_bytes())
            for m in (tail, precise, T.scene)
        },
        trainer=digest(Path(__file__).read_bytes()),
    )


def run(b, key, cut, pilot=False):
    recipe = identity(key, pilot)
    records = []
    for split, count in enumerate(recipe["counts"]):
        rows = []
        for i in range(count):
            scene = item(i, recipe["start"] + 1000 * split + i)
            rows.append(observe(scene, b, cut))
            if (i + 1) % 24 == 0:
                print(split, i + 1, sum(d["proposed"] for d in rows), flush=True)
        records.append(rows)
    offsets, support = fit(*records, pilot=pilot)
    report = dict(
        **recipe,
        support=support,
        offsets={k: asdict(v) for k, v in offsets.items()},
        records=digest(canonical(records)),
        proposals=[sum(d["proposed"] for d in r) for r in records],
    )

    return dict(**report, checksum=digest(canonical(report)))


def load(path, key, pilot=False):
    raw = path.read_bytes()
    doc = parse(raw)
    if (
        raw != canonical(doc) + b"\n"
        or doc.get("checksum")
        != digest(canonical({k: v for k, v in doc.items() if k != "checksum"}))
        or any(doc.get(k) != v for k, v in identity(key, pilot).items())
        or set(doc["offsets"]) != set(tail.METHODS)
    ):
        raise ValueError("unmatched endpoint calibration")
    return {k: tail.Offset(**v) for k, v in doc["offsets"].items()}, digest(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("thresholds", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    cut, key = confirm.limits(a.thresholds)
    doc = run(bundles.load(), key, cut, pilot=a.pilot)
    print(
        R.save(a.output, canonical(doc) + b"\n", a.verify),
        doc["offsets"],
        doc["support"],
    )


if __name__ == "__main__":
    main()
