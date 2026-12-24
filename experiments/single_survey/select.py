"""Lock one network and the conventional rule before seeing a test image."""

from __future__ import annotations
import argparse
from pathlib import Path

from hazard_map import analytic, dataset
from rover_replay.records import canonical, digest, parse, seal

from . import cache, model, project


def choose(images, folder, *, pilot=False, verify=False):
    spec, _, identity = cache.catalog(images, "fit")
    dev = cache.read(images, "dev")
    if (
        dataset.context(spec) != dataset.context(dev.spec)
        or spec["seed"] != (903127 if pilot else 386127)
        or (spec["groups"], dev.spec["groups"])
        != ((512, 512) if pilot else (12288, 1024))
    ):
        raise ValueError("survey development data")
    ids = {}
    scores = {}
    for arm in project.KINDS:
        m = model.Model.load(folder / arm, arm)
        if (
            m.meta["fit"] != identity
            or m.meta["dev"] != dev.identity
            or m.meta["context"] != dataset.context(spec)
            or m.meta["recipe"]["epochs"] != (2 if pilot else model.EPOCHS)
        ):
            raise ValueError("model selection data")
        ids[arm] = m.identity
        scores[arm] = model.selection(m.meta)["iou"]
    # Preserve arm priority across canonical JSON sorting.
    doc = dict(
        format="single-selection-1",
        scope="synthetic",
        pilot=pilot,
        fit=identity,
        dev=dev.identity,
        ids=ids,
        scores=scores,
        selected=max(project.KINDS, key=scores.get),
        geometry=analytic.fit(dev),
        conventional=digest(Path(analytic.__file__).read_bytes()),
    )
    raw = canonical(doc) + b"\n"
    path = folder / "selection.json"
    if verify:
        if path.read_bytes() != raw:
            raise ValueError("different single-image selection")
    else:
        seal(path, raw)
    return doc, digest(raw)


def load(folder, pilot=False):
    raw = (folder / "selection.json").read_bytes()
    doc = parse(raw)
    models = {name: model.Model.load(folder / name, name) for name in project.KINDS}
    if (
        canonical(doc) + b"\n" != raw
        or doc["format"] != "single-selection-1"
        or doc["scope"] != "synthetic"
        or doc["pilot"] is not pilot
        or doc["conventional"] != digest(Path(analytic.__file__).read_bytes())
        or doc["ids"] != {k: v.identity for k, v in models.items()}
        or doc["scores"]
        != {k: model.selection(v.meta)["iou"] for k, v in models.items()}
        or doc["selected"] != max(project.KINDS, key=doc["scores"].get)
        or any(
            m.meta["fit"] != doc["fit"]
            or m.meta["dev"] != doc["dev"]
            or m.meta["recipe"]["epochs"] != (2 if pilot else model.EPOCHS)
            for m in models.values()
        )
    ):
        raise ValueError("bad single-image selection")
    return doc, models, digest(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("images", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    doc, key = choose(**vars(p.parse_args()))
    print(doc["geometry"], doc["scores"], doc["selected"])
    print(key)


if __name__ == "__main__":
    main()
