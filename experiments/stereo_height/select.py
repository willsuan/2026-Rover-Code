"""Freeze one geometry rule and one network using only the development partition."""

from __future__ import annotations
import argparse
from pathlib import Path
import cv2

from hazard_map import analytic, dataset
from rover_replay.records import canonical, digest, parse, seal
from single_survey import model as survey

from . import measure, model


def selection(folder, fit, dev, geometry, pilot):
    models = {k: model.Model.load(folder / k, k) for k in measure.ARMS}
    context = models[measure.ARMS[0]].net.meta["context"]
    scores = {}
    for k, m in models.items():
        doc = m.net.meta
        if (
            doc["fit"] != fit
            or doc["dev"] != dev
            or doc["context"] != context
            or context["pilot"] is not pilot
            or doc["recipe"]["epochs"] != (2 if pilot else survey.EPOCHS)
        ):
            raise ValueError("stereo model data")
        scores[k] = survey.selection(doc)["iou"]
    record = dict(
        format="stereo-height-selection-1",
        scope="synthetic",
        pilot=pilot,
        fit=fit,
        dev=dev,
        ids={k: m.net.identity for k, m in models.items()},
        scores=scores,
        selected=max(measure.ARMS, key=scores.get),
        geometry=geometry,
        conventional=digest(Path(analytic.__file__).read_bytes()),
    )
    return record, models


def choose(images, folder, *, pilot=False, verify=False):
    from . import cache

    fit_spec, _, fit = cache.catalog(images, "fit", pilot)
    dev = cache.read(images, "dev", pilot=pilot)
    doc, models = selection(folder, fit, dev.identity, analytic.fit(dev), pilot)
    if dataset.context(fit_spec) != dataset.context(dev.spec) or any(
        m.net.meta["context"] != dataset.context(fit_spec) for m in models.values()
    ):
        raise ValueError("stereo measurement context")
    path = folder / "selection.json"
    raw = canonical(doc) + b"\n"
    if verify:
        if path.read_bytes() != raw:
            raise ValueError("changed development winner")
    else:
        seal(path, raw)
    return doc, digest(raw)


def load(folder, pilot=False):
    raw = (folder / "selection.json").read_bytes()
    doc = parse(raw)
    expected, models = selection(folder, doc["fit"], doc["dev"], doc["geometry"], pilot)
    if canonical(expected) + b"\n" != raw:
        raise ValueError("stereo training selection")
    return expected, models, digest(raw)


def main():
    cv2.setNumThreads(1)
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
