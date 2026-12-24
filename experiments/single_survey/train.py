"""Fit a predeclared single-image arm on the same training and dev scenes."""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
from hazard_map import blocks, dataset, learn, train
from rover_replay.records import canonical, digest, seal

from . import cache, model, project


def run(images, folder, arm, *, verify=False, progress=None, pilot=False):
    dev = cache.read(images, "dev", arm=arm)
    d = cache.read(images, "fit", arm=arm)
    counts = (len(d.features), len(dev.features))
    if counts != ((512, 512) if pilot else (12288, 1024)) or d.spec["seed"] != (
        903127 if pilot else 386127
    ):
        raise ValueError("unexpected training set")
    settings = dict(
        seed=model.SEED, epochs=2 if pilot else model.EPOCHS, batch_size=model.BATCH
    )
    best, params, rows = train.fit(
        d, dev, project.KINDS[arm], **settings, progress=progress
    )
    blob = blocks.encode(params)
    meta = dict(
        **model.format_for(arm),
        threshold=best["threshold"],
        epoch=best["epoch"],
        context=dataset.context(d.spec),
        fit=d.identity,
        dev=dev.identity,
        weights=digest(blob),
        history=rows,
        recipe=settings,
        torch=str(torch.__version__),
        numpy=np.__version__,
        training=digest(Path(__file__).read_bytes()),
        optimizer=digest(Path(train.__file__).read_bytes()),
        network=digest(Path(learn.__file__).read_bytes()),
    )
    for name, data in (("weights.npz", blob), ("model.json", canonical(meta) + b"\n")):
        path = folder / arm / name
        if verify:
            if path.read_bytes() != data:
                raise ValueError("changed single-image fit " + name)
        else:
            seal(path, data)
    return model.Model.load(folder / arm, arm).identity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("images", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("arm", choices=project.KINDS)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    print(
        run(**vars(p.parse_args()), progress=lambda x: print(x, flush=True)), flush=True
    )


if __name__ == "__main__":
    main()
