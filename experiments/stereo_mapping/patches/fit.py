"""Fit the frozen geometry architecture to distinctive reciprocal stereo patches."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import cv2 as cv
import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from stereo_odometry import motion
from stereo_odometry.window.source import resolve
from study_io.opencv import serial

from .. import collect, filter, memory, quality, rays, synthetic
from ..cpu import predict
from . import identity, inference, match, model


def source(study, accelerate):
    models, parent = filter.load(study / "model.json")
    raw = (study / "procedural" / "model.json").read_bytes()
    procedural = parse(raw)
    if procedural["code"] != synthetic.identity():
        raise ValueError("changed procedural model identity")
    engine = (
        predict.Native(models["temporal"], accelerated=True)
        if accelerate
        else predict.Reference(models["temporal"])
    )
    info = dict(
        parent=parent,
        procedural=digest(raw),
        opencv=serial(),
        columns=list(rays.INPUT),
        accelerated=accelerate,
        code=identity(),
    )
    if accelerate:
        info["module"] = digest(Path(engine.cpu.__file__).read_bytes())
    return engine, quality.Model.load(procedural), info


def examples(root, engine, split):
    route = resolve(collect.ROUTES[split])
    cv.setRNGSeed(collect.SEED)
    every = 2 if split == "fit" else 4
    rows, groups = [], []
    history, previous = None, 0
    for index, stamp, pair in route.frames(root):
        if not collect.selected(split, index):
            history = None
            continue
        step = None
        if history is not None and stamp - previous <= collect.GAP_US:
            try:
                step = memory.predict(history, pair.left)
            except motion.Lost:
                pass
        if step is not None and (index - route.first) % every == 0:
            observed = inference.common(engine, history, pair.left, step)
            labels = match.reciprocal(pair)
            i, j = inference.intersect(observed.indices, labels)
            rows.append(np.column_stack((observed.data[i], labels.disparity[j])))
            groups.append([index, labels.corners, len(labels.indices), len(i)])
            if len(groups) % 100 == 0:
                print("sampled", split, len(groups), flush=True)
        history = memory.update(pair, step)
        previous = stamp
    samples = np.concatenate(rows)
    print(split, len(samples), len(groups), flush=True)
    info = dict(
        archive=route.archive,
        section=route.number,
        samples=len(samples),
        groups=groups,
        sha256=digest(samples.tobytes()),
    )
    return (samples[:, :-1], samples[:, -1]), info


def load(study, accelerate):
    engine, procedural, source_info = source(study, accelerate)
    path = study / "patches" / "model.json"
    if path.stat().st_size > 500000:
        raise ValueError("oversized patch model")
    raw = path.read_bytes()
    data = parse(raw)
    if data["source"] != source_info or canonical(data) != raw:
        raise ValueError("different patch model source")
    for split, number in collect.ROUTES.items():
        route = resolve(number)
        info = data[split]
        if info["section"] != number or info["archive"] != route.archive:
            raise ValueError("wrong patch archive")
        previous, total = route.first, 0
        for index, corners, labels, count in info["groups"]:
            if not (
                previous < index <= route.last
                and (index - route.first) % (2 if split == "fit" else 4) == 0
                and collect.selected(split, index)
                and collect.selected(split, index - 1)
                and 0 <= count <= labels <= corners <= 480
            ):
                raise ValueError("invalid patch split")
            previous = index
            total += count
        if not total or total != info["samples"]:
            raise ValueError("wrong patch counts")

    def weights(name):
        return {k: np.asarray(v, np.float32) for k, v in data[name].items()}

    models = dict(
        controls=model.Controls(**weights("controls")),
        procedural=procedural,
        patch=quality.Model(weights("patch")),
    )
    return engine, models, source_info, digest(raw)


def run(root, study, accelerate):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    engine, _, source_info = source(study, accelerate)
    train_set, fitting = examples(root, engine, "fit")
    dev_set, selection = examples(root, engine, "dev")
    controls = model.fit(*train_set)
    patch, trace = quality.fit(train_set, dev_set)
    info = dict(
        source=source_info,
        fit=fitting,
        dev=selection,
        controls=controls.export(),
        patch=patch.export(),
        trace=trace,
        torch=str(torch.__version__),
        numpy=np.__version__,
    )
    if identity() != source_info["code"]:
        raise ValueError("changed patch model source")
    seal(study / "patches" / "model.json", canonical(info))
    print("selected epoch", np.argmin(trace) + 1, "model", load(study, accelerate)[-1])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument("--accelerate", action="store_true")
    args = parser.parse_args()
    run(args.root, args.study, args.accelerate)


if __name__ == "__main__":
    main()
