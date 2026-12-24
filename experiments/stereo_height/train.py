"""Train or exactly regenerate one matched raw stereo estimator."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from hazard_map import blocks, dataset, learn, train
from rover_replay.records import canonical, digest, seal
from single_survey import model as survey

from . import cache, measure, model


def run(images, folder, arm, *, pilot=False, verify=False, progress=None):
    dev = cache.read(images, "dev", pilot=pilot, arm=arm)
    fit = cache.read(images, "fit", pilot=pilot, arm=arm)
    cfg = dict(
        seed=survey.SEED, epochs=2 if pilot else survey.EPOCHS, batch_size=survey.BATCH
    )
    best, params, history = train.fit(fit, dev, "context", **cfg, progress=progress)
    blob = blocks.encode(params)
    meta = dict(
        **model.schema(arm),
        context=dataset.context(fit.spec),
        fit=fit.identity,
        dev=dev.identity,
        recipe=cfg,
        threshold=best["threshold"],
        epoch=best["epoch"],
        history=history,
        weights=digest(blob),
        training=digest(Path(__file__).read_bytes()),
        optimizer=digest(Path(train.__file__).read_bytes()),
        network=digest(Path(learn.__file__).read_bytes()),
        torch=str(torch.__version__),
        numpy=np.__version__,
    )
    for name, data in (("weights.npz", blob), ("model.json", canonical(meta) + b"\n")):
        path = folder / arm / name
        if verify:
            if path.read_bytes() != data:
                raise ValueError("non-reproducible stereo " + name)
        else:
            seal(path, data)
    return model.Model.load(folder / arm, arm).net.identity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("images", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("arm", choices=measure.ARMS)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    print(
        run(**vars(p.parse_args()), progress=lambda x: print(x, flush=True)), flush=True
    )


if __name__ == "__main__":
    main()
