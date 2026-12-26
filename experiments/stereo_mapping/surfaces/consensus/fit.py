"""Fit same-coverage disparity estimators using synthetic close views only."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from study_io.opencv import serial

from ... import quarry
from .. import fit as disk, scan
from . import (
    TRAIN,
    DEV,
    MODELS,
    LIMIT,
    COUNT,
    CANDIDATES,
    CONTEXT,
    model,
    observations,
    queries,
    rays,
)


def identity():
    import _surface_checks

    folder = Path(__file__).parent
    return dict(
        opencv=serial(),
        parent=disk.identity(),
        module=digest(Path(_surface_checks.__file__).read_bytes()),
        code={
            name: digest((folder / name).read_bytes())
            for name in (
                "__init__.py",
                "observations.py",
                "queries.py",
                "rays.py",
                "fit.py",
                "model.py",
                "PROTOCOL.md",
                "../../train.py",
            )
        },
    )


def examples(seed):
    if seed not in TRAIN + DEV:
        raise ValueError("unexpected close-view training site")
    maps, poses = observations.reconstruct(seed, COUNT)
    field = quarry.terrain(seed)
    rows, groups = [], []
    rng = np.random.default_rng([4417, seed])
    for q in queries.requested(field, poses[0]):
        coarse = scan.render(maps.coarse, q.camera_from_map)
        evidence = rays.intersections(maps, coarse, q.camera_from_map)
        sites = rays.propose(coarse, evidence)
        del evidence
        _, truth = quarry.picture(field, quarry.CAMERA, q.pose)
        labels = truth.ravel()[sites.indices]
        valid = np.flatnonzero(labels > 0)
        sample = np.sort(rng.choice(valid, min(len(valid), LIMIT), replace=False))
        rows.append(np.column_stack((sites.data[sample], labels[sample])))
        groups.append(
            dict(
                index=q.index,
                samples=len(sample),
                eligible=len(labels),
                finite=len(valid),
                identities=digest(sites.indices[sample].astype("<i8").tobytes()),
            )
        )
    if not rows or not sum(r["samples"] for r in groups):
        raise ValueError("no close query supervision")
    data = np.concatenate(rows)
    record = dict(seed=seed, groups=groups, sha256=digest(data.tobytes()))
    print("terrain", seed, len(data), "samples", len(groups), "cameras", flush=True)
    return data, record


def collect(seeds):
    data, records = zip(*(examples(seed) for seed in seeds), strict=True)
    rows = np.concatenate(data)
    return (rows[:, :-1], rows[:, -1]), list(records)


def load(output):
    path = output / "model.json"
    if path.stat().st_size > 500000:
        raise ValueError("oversize depth model")
    raw = path.read_bytes()
    info = parse(raw)
    if (
        raw != canonical(info)
        or info["source"] != identity()
        or info["candidates"] != list(CANDIDATES)
        or info["context"] != list(CONTEXT)
        or set(info["models"]) != set(MODELS)
    ):
        raise ValueError("changed close-view model")
    for key, seeds in (("fit", TRAIN), ("dev", DEV)):
        if [r["seed"] for r in info[key]] != list(seeds):
            raise ValueError("different training split")
        for item in info[key]:
            ids = [g["index"] for g in item["groups"]]
            if (
                not ids
                or sorted(set(ids)) != ids
                or min(ids) < 0
                or max(ids) > 2
                or any(
                    not 0 <= g["samples"] == min(g["finite"], LIMIT) <= g["eligible"]
                    for g in item["groups"]
                )
            ):
                raise ValueError("changed close-view samples")
    return {
        name: model.Model(
            name, {k: np.asarray(v, np.float32) for k, v in params.items()}
        )
        for name, params in info["models"].items()
    }, digest(raw)


def run(output):
    import torch

    source = identity()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    train, training = collect(TRAIN)
    dev, validation = collect(DEV)
    losses, values = {}, {}
    print(
        "controls",
        dict(
            zip(
                CANDIDATES,
                np.mean(
                    np.abs(dev[0][:, : len(CANDIDATES)] - dev[1][:, None]),
                    axis=0,
                    dtype=float,
                ).tolist(),
                strict=True,
            )
        ),
        flush=True,
    )
    for name in MODELS:
        chosen, losses[name] = model.fit(name, train, dev)
        values[name] = chosen.export()
        print(name, min(losses[name]), "epoch", 1 + np.argmin(losses[name]), flush=True)
    if source != identity():
        raise ValueError("training source changed")
    report = dict(
        source=source,
        fit=training,
        dev=validation,
        losses=losses,
        models=values,
        candidates=list(CANDIDATES),
        context=list(CONTEXT),
        torch=str(torch.__version__),
        numpy=np.__version__,
    )
    seal(output / "model.json", canonical(report))
    print("model", load(output)[1], flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
