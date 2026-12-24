"""Freeze the comparison on development data. No opening calibration or test files."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from rover_replay.records import parse, digest
from . import design as D, model as M, cohort as C, edges as E


def training_code():
    return digest(Path(__file__).with_name("train.py").read_bytes())


def code():
    return C.software() | {
        "selection": digest(Path(__file__).read_bytes()),
        "training": training_code(),
    }


def name(p):
    return p.kind + "_" + p.mode if p.kind in ("fixed", "tuned") else p.kind


def criterion(row):
    p = row["recipe"]
    return (
        row["validation"]["cost_m"],
        E.MODES.index(p["mode"]),
        p["kind"] in D.LEARNED,
    )


def trained(folder, arm, ids, pilot):
    root = folder / arm
    raw = (root / "fit.json").read_bytes()
    fit = parse(raw)
    release = M.decode((root / "model.json").read_bytes(), fit["model"])
    history = fit["history"]
    if (
        fit["format"] != "keyframe-fit-1"
        or fit["scope"] != "synthetic"
        or fit["pilot"] is not pilot
        or fit["arm"] != arm
        or release.recipe.kind != arm
        or fit["code"] != C.software()
        or fit["fit"] != training_code()
        or fit["inputs"] != ids
        or fit["parameters"] != sum(t.size for t in release.weights.values())
        or fit["portable_max_m"] > 1.0e-5
        or fit["epochs"] != (2 if pilot else 36)
        or [row["epoch"] for row in history] != list(range(1, fit["epochs"] + 1))
        or min(history, key=lambda x: x["cost_m"])["epoch"] != fit["epoch"]
    ):
        raise ValueError("inconsistent training result")
    return release, fit, digest(raw)


def compare(source, folder):
    fit, dev, groups = source.development()
    ids = fit.ids | dev.ids
    del fit
    candidates = {}
    grid = []
    signals = {}
    for p in D.controls():
        tag = name(p)
        target = p.mode if p.kind != "prior" else "prior"
        if target not in signals:
            signals[target] = D.prepare(dev.sensor, p)
        reader = M.Model(p, {})
        y, _, _ = reader.evaluate(dev.sensor, signals[target])
        row = dict(
            recipe=asdict(p),
            validation=C.score(dev.truth, y, groups),
            model=digest(M.encode(reader)),
        )
        grid.append(row)
        if tag not in candidates or criterion(row) < criterion(candidates[tag][0]):
            candidates[tag] = (row, reader)
    for arm in D.LEARNED:
        reader, details, key = trained(folder, arm, ids, source.pilot)
        y, _, _ = reader.evaluate(dev.sensor)
        validation = C.score(dev.truth, y, groups)
        if validation != details["validation"]:
            raise ValueError("development score changed")
        row = dict(
            recipe=asdict(reader.recipe),
            validation=validation,
            model=reader.key,
            fit=key,
            epoch=details["epoch"],
            parameters=details["parameters"],
        )
        candidates[arm] = (row, reader)
    rows = {k: x[0] for k, x in candidates.items()}
    choice = min(rows, key=lambda k: criterion(rows[k]))
    doc = dict(
        format="keyframe-selection-1",
        scope="synthetic",
        pilot=source.pilot,
        code=code(),
        inputs=ids,
        order=list(rows),
        controls=grid,
        methods=rows,
        selected=choice,
    )
    return doc, {k: x[1] for k, x in candidates.items()}


def run(source, folder, verify=False):
    doc, candidates = compare(source, folder)
    name = doc["selected"]
    C.save(folder / "selected.json", M.encode(candidates[name]), verify)
    return name, C.store(folder / "selection.json", doc, verify)


def read(source, folder):
    raw = (folder / "selection.json").read_bytes()
    saved = parse(raw)
    doc, readers = compare(source, folder)
    if C.canonical(doc) + b"\n" != raw:
        raise ValueError("selection differs from development replay")
    name = saved["selected"]
    if (folder / "selected.json").read_bytes() != M.encode(readers[name]):
        raise ValueError("incorrect selected model")
    return name, readers, digest(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("search", "pool", "data", "folder"):
        p.add_argument(name, type=Path)
    for flag in ("pilot", "verify"):
        p.add_argument("--" + flag, action="store_true")
    a = p.parse_args()
    print(*run(C.Source(a.search, a.pool, a.data, a.pilot), a.folder, a.verify))


if __name__ == "__main__":
    main()
