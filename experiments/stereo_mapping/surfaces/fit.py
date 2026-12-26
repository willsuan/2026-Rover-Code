"""Fit and select the retrospective disk confidence function on separate terrain."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from study_io.opencv import serial
from .. import cloud, quarry, quality, synthetic
from . import DEV, FEATURES, QUERIES, SAMPLES, TRAIN, reliability, scan


def identity():
    folder = Path(__file__).parent
    names = (
        "PROTOCOL.md",
        "__init__.py",
        "surfaces.cpp",
        "scan.py",
        "reliability.py",
        "fit.py",
        "compare.py",
    )
    return dict(
        parent=synthetic.identity(),
        cloud=digest(Path(cloud.__file__).read_bytes()),
        surfaces={name: digest((folder / name).read_bytes()) for name in names},
    )


def examples(seed):
    if seed not in TRAIN + DEV:
        raise ValueError("unexpected fitting terrain")
    surface, ref = scan.reconstruct(seed, labels=False)
    field = quarry.terrain(seed)
    rng = np.random.default_rng([7501, seed])
    groups, rows = [], []
    for query in scan.requested(ref.poses):
        mapped = scan.render(surface, query.camera_from_map)
        valid = np.flatnonzero(mapped.support)
        indices = np.sort(rng.choice(valid, min(len(valid), SAMPLES), replace=False))
        winners = mapped.winner.ravel()[indices]
        _, d = quarry.picture(field, quarry.CAMERA, query.pose)
        labels = quality.good(mapped.disparity.ravel()[indices], d.ravel()[indices])
        groups.append(
            dict(index=query.index, samples=len(indices), bad=int(np.sum(~labels)))
        )
        rows.append(np.column_stack((surface.features[winners], labels)))
    values = np.concatenate(rows)
    print(
        "terrain", seed, len(surface.points), "disks", len(values), "rays", flush=True
    )
    return values, dict(
        seed=seed,
        disks=len(surface.points),
        groups=groups,
        sha256=digest(values.tobytes()),
    )


def collect(seeds):
    arrays, records = zip(*(examples(seed) for seed in seeds), strict=True)
    x = np.concatenate(arrays)
    return (x[:, :-1], x[:, -1]), list(records)


def train(output):
    import torch

    opencv = serial()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    source = identity()
    x, training = collect(TRAIN)
    v, validation = collect(DEV)
    models, losses = reliability.fit(x, v)
    selected = reliability.selected(losses)
    package = dict(
        version=1,
        source=source,
        features=list(FEATURES),
        training=training,
        validation=validation,
        losses=losses,
        selected=selected,
        models={k: m.export() for k, m in models.items()},
        torch=str(torch.__version__),
        numpy=np.__version__,
        opencv=opencv,
    )
    if identity() != source:
        raise ValueError("surface sources changed")
    seal(output / "model.json", canonical(package))
    print(
        "model",
        load(output)[2],
        selected,
        {k: min(v) for k, v in losses.items()},
        flush=True,
    )


def load(output):
    path = output / "model.json"
    if path.stat().st_size > 300_000:
        raise ValueError("oversize surface model")
    raw = path.read_bytes()
    info = parse(raw)
    if (
        canonical(info) != raw
        or info.get("version") != 1
        or info.get("source") != identity()
        or info.get("features") != list(FEATURES)
        or set(info["models"]) != set(reliability.KINDS)
        or info["selected"] != reliability.selected(info["losses"])
    ):
        raise ValueError("invalid surface study identity")
    for name, seeds in (("training", TRAIN), ("validation", DEV)):
        if [entry["seed"] for entry in info[name]] != list(seeds) or any(
            [item["index"] for item in entry["groups"]] != list(QUERIES)
            or any(not 0 < item["samples"] <= SAMPLES for item in entry["groups"])
            for entry in info[name]
        ):
            raise ValueError("invalid surface fit schedule")
    models = {
        kind: reliability.Model(
            kind, {k: np.array(v, np.float32) for k, v in weights.items()}
        )
        for kind, weights in info["models"].items()
    }
    return models, info["selected"], digest(raw)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    train(parser.parse_args().output)


if __name__ == "__main__":
    main()
