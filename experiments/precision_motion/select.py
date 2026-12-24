"""Compare all candidates using development data only. Recheck every weight file."""

from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import argparse

from rover_replay.records import canonical, parse, digest
from keyframe_motion import cohort as archive
from . import capture as C, dataset as D, fusion as F, model as M, validation as V


def training_code():
    return dict(
        driver=digest(Path(__file__).with_name("train.py").read_bytes()),
        loss=digest(Path(archive.__file__).with_name("train.py").read_bytes()),
        code=D.code(F, M, V),
    )


def candidates(folder, pilot, inputs):
    for rule in F.rules():
        yield M.Model(rule, {}), None, None
    software = training_code()
    for arm in F.LEARNED:
        target = folder / arm
        doc = (target / "fit.json").read_bytes()
        d = parse(doc)
        recipe = F.Recipe(arm)
        h = d["history"]
        if (
            canonical(d) + b"\n" != doc
            or d["format"] != "precision-fit-1"
            or d["scope"] != "synthetic"
            or d["inputs"] != inputs
            or d["recipe"] != asdict(recipe)
            or d["pilot"] is not pilot
            or any(d[k] != v for k, v in software.items())
            or len(h) != d["epoch_count"]
            or not h
            or d["epoch"] != min(h, key=lambda x: x["cost_m"])["epoch"]
            or not 0.0 <= d["max_reader_m"] <= 1.0e-5
        ):
            raise ValueError("changed fit history " + arm)
        model = M.decode((target / "model.json").read_bytes(), d["model"])
        if model.recipe != recipe:
            raise ValueError("different learned filter")
        yield model, digest(doc), d


def choose(source, folder):
    data = source.open("train")
    dev = source.open("dev")
    D.disjoint(data, dev)
    inputs = data.identities | dev.identities
    del data
    rows = {}
    models = {}
    best = None
    # All rules use the same unmodified metric measurements.
    prepared = F.prepare(dev.sensor, F.Recipe("direct"))
    for model, key, fit in candidates(folder, source.pilot, inputs):
        p = model.recipe
        if fit:
            poses = model.evaluate(dev.sensor)[0]
        else:
            gates = F.conventional(p, prepared)
            poses = F.integrate(dev.sensor["pose"], prepared, gates)
        score = V.score(dev, poses)
        if fit and score != fit["validation"]:
            raise ValueError("cannot reproduce development result")
        if p.key in models:
            raise ValueError("duplicate candidate")
        models[p.key] = model
        rows[p.key] = dict(
            **score,
            model=digest(M.encode(model)),
            recipe=asdict(p),
            epoch=fit["epoch"] if fit else None,
            fit=key,
        )
        if best is None or score["cost_m"] < rows[best]["cost_m"]:
            best = p.key
    return dict(
        format="precision-selection-1",
        scope="synthetic",
        pilot=source.pilot,
        driver=digest(Path(__file__).read_bytes()),
        code=training_code(),
        inputs=inputs,
        choice=best,
        candidates=rows,
    ), models


def publish(source, folder, verify=False):
    doc, _ = choose(source, folder)
    return doc["choice"], archive.store(folder / "selection.json", doc, verify)


def read(source, folder):
    d, models = choose(source, folder)
    raw = (folder / "selection.json").read_bytes()
    if raw != canonical(d) + b"\n":
        raise ValueError("different metric-filter selection")
    return d["choice"], models, digest(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    C.arguments(p)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    print(*publish(D.Source(C.paths(a), a.pilot), a.folder, a.verify))


if __name__ == "__main__":
    main()
