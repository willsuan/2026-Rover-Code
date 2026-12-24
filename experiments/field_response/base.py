"""Fit the conventional models once. No evaluation or target data enter this step."""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from rover_replay.records import canonical, parse, seal, digest
from . import data as D, chassis as C, kernel as K, metrics as M, reader as R


def identity(*modules):
    return {
        module.__name__: digest(Path(module.__file__).read_bytes())
        for module in modules
    }


def source(robot):
    return dict(
        code=identity(D, C, K, M, R),
        table=D.FILES[robot][0].sha,
        groups={k: D.schedule(robot, k)[1].tolist() for k in ("fit", "dev")},
    )


def fit(root, robot):
    train = D.load(root, robot, "fit")
    dev = D.load(root, robot, "dev")
    model, loss = C.fit(train)
    config, values = K.choose(train, dev, model)
    metrics = dict(
        ideal=M.score(dev, C.ideal(dev.request)),
        identified=M.score(dev, model.predict(dev.request)),
        kernel=min(values),
    )
    return dict(
        format="drive-dynamics-1",
        source=source(robot),
        model=model.document(),
        kernel=config,
        lag_loss=loss,
        kernel_development=values,
        development=metrics,
    )


def save(file, data, verify):
    buffer = canonical(data) + b"\n"
    if verify:
        if file.read_bytes() != buffer:
            raise ValueError("differing result " + file.name)
    else:
        seal(file, buffer)
    return digest(buffer)


def load(models, robot):
    raw = (Path(models) / robot / "base.json").read_bytes()
    v = parse(raw)
    if (
        canonical(v) + b"\n" != raw
        or v["format"] != "drive-dynamics-1"
        or v["source"] != source(robot)
        or tuple(v["kernel"]) != K.GRID[int(np.argmin(v["kernel_development"]))]
        or v["model"]["vehicle"] != robot
        or v["model"]["delay"] != C.DELAYS[int(np.argmin(v["lag_loss"]))]
    ):
        raise ValueError("response data or recipe changed")
    return C.Identified.restore(v["model"]), tuple(v["kernel"]), digest(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    for robot in D.ROBOTS:
        item = fit(args.root, robot)
        key = save(args.out / robot / "base.json", item, args.verify)
        print(robot, key, item["development"], flush=True)


if __name__ == "__main__":
    main()
