"""Recompute both local and extended observations on all original test recordings."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import cv2
import numpy as np

from rover_replay.records import canonical, parse, digest, seal
from . import cache, data, model, stress, wide, compare_wide as scores, evaluate


def baseline(folder, reader, pilot):
    raw = (folder / "results.json").read_bytes()
    report = parse(raw)
    if (
        report["format"] != "gap-evaluation-1"
        or report["pilot"] is not pilot
        or report["scope"] != "synthetic"
        or report["code"] != digest(Path(evaluate.__file__).read_bytes())
        or report["selection"] != reader.key
        or report["selected"] != reader.method
        or set(report["parts"]) != set(tuple(data.SIZES)[2:])
    ):
        raise ValueError("different main evaluation")
    return report["parts"], digest(raw)


def predictions(folder, source, root, evidence, method):
    cache_key = cache.repository(source, root).inventory()[1]
    part = source.recipe["part"]
    raw = (folder / (part + ".npz")).read_bytes()
    if cache_key != evidence["source"] or digest(raw) != evidence["records"]:
        raise ValueError("different test records")
    with np.load(io.BytesIO(raw), allow_pickle=False) as a:
        prior = a["prior"]
        reported = dict(
            truth=a["truth"],
            prior=prior,
            local=prior + a["change_spectral"],
            selected=prior + a["change_" + method],
        )
    if any(
        x.shape != (source.recipe["groups"], 2) or not np.isfinite(x).all()
        for x in reported.values()
    ):
        raise ValueError("invalid reference array")
    return reported


def check(case, reference, index):
    scores.check(case)
    diff = {}
    for key, values in reference.items():
        expected = values[index]
        actual = case["truth"] if key == "truth" else case["estimates"][key]
        error = float(np.max(np.abs(expected - actual)))
        if error > (0 if key in ("truth", "prior") else 1e-9):
            raise ValueError("different " + key + " displacement")
        diff[key] = error
    return diff


def run(
    directory, root, weights, folder, out, *, pilot=False, verify=False, progress=None
):
    cv2.setNumThreads(1)
    reader = model.Model.load(weights, pilot=pilot)
    inputs, key = baseline(folder, reader, pilot)
    parts = {}
    for part in tuple(data.SIZES)[2:]:
        source = data.repository(directory, part, pilot)
        expected = predictions(folder, source, root, inputs[part], reader.method)
        rows = []
        delta = {k: 0.0 for k in expected}
        for i, (record, x) in enumerate(source.read()):
            case = stress.one(x, reader)
            if record["index"] != i or case["views"] != record["views"]:
                raise ValueError("changed stereo observation")
            errors = check(case, expected, i)
            for k in errors:
                delta[k] = max(delta[k], errors[k])
            rows.append(dict(appearances={part: case}))
            if progress and (i + 1) % 128 == 0:
                progress(f"{part} {i + 1}")
        if len(rows) != source.recipe["groups"]:
            raise ValueError("incomplete replay")
        parts[part] = dict(
            summary=scores.summarize(rows, [part]),
            max_difference_m=delta,
            replay=digest(canonical(rows)),
            raw=source.inventory()[1],
        )
        if progress:
            progress(f"{part} accepted {len(parts[part]['summary']['changes'])}")
    blob = (
        canonical(
            dict(
                format="wide-replay-1",
                scope="synthetic",
                pilot=pilot,
                baseline=key,
                selected=reader.method,
                dependencies=cache.identity(),
                source={
                    m.__name__: digest(Path(m.__file__).read_bytes())
                    for m in (stress, scores, wide)
                },
                code=digest(Path(__file__).read_bytes()),
                parts=parts,
            )
        )
        + b"\n"
    )
    if verify:
        if out.read_bytes() != blob:
            raise ValueError("changed wide replay")
    else:
        seal(out, blob)
    return digest(blob)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "root", "weights", "folder", "out"):
        p.add_argument(name, type=Path)
    for name in ("verify", "pilot"):
        p.add_argument("--" + name, action="store_true")
    print(run(**vars(p.parse_args()), progress=lambda x: print(x, flush=True)))


if __name__ == "__main__":
    main()
