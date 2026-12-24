"""Lock the strongest worst-appearance score before reading a held view."""

from __future__ import annotations

import argparse
from pathlib import Path

from rover_replay.records import canonical, digest, parse, seal

from .. import model
from . import schedule as S


def decision(folder, pilot):
    first = None
    scores, ids, models = {}, {}, {}
    for arm, channels in S.ARMS.items():
        m = model.Model.load(folder / arm, channels)
        meta = m.net.meta
        scores[arm] = S.validate(meta, arm, pilot)["iou"]
        if meta["code"][S.__name__] != digest(Path(S.__file__).read_bytes()):
            raise ValueError("changed lighting schedule")
        stamp = {
            k: meta[k] for k in ("context", "lighting", "fit", "dev", "trainer", "code")
        }
        if first is None:
            first = stamp
        if stamp != first:
            raise ValueError("unpaired training and development data")
        models[arm] = m
        ids[arm] = m.net.identity
    choice = max(S.ARMS, key=scores.get)
    return dict(
        format="stereo-light-1",
        scope="synthetic",
        pilot=pilot,
        fit=first["fit"],
        dev=first["dev"],
        scores=scores,
        ids=ids,
        selected=choice,
    ), models


def choose(original, lights, folder, *, pilot=False, verify=False):
    from hazard_map import blocks
    from . import data

    doc, _ = decision(folder, pilot)
    for part in ("fit", "dev"):
        spec = data.recipe(part, pilot)
        base = data.cache.catalog(original, part, pilot)[2]
        other = blocks.inventory(lights / part, spec)[1]
        if [base, other] != doc[part]:
            raise ValueError("lighting development identities")
    raw = canonical(doc) + b"\n"
    path = folder / "selection.json"
    if verify:
        if raw != path.read_bytes():
            raise ValueError("lighting selection changed")
    else:
        seal(path, raw)
    return doc, digest(raw)


def load(folder, pilot=False):
    doc, models = decision(folder, pilot)
    raw = (folder / "selection.json").read_bytes()
    if parse(raw) != doc or raw != canonical(doc) + b"\n":
        raise ValueError("lighting selection")
    return doc, models, digest(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "lights", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    doc, key = choose(**vars(p.parse_args()))
    print(doc["scores"], doc["selected"])
    print(key)


if __name__ == "__main__":
    main()
