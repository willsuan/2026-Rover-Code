"""Refit the earlier adaptive motion estimator on the same rolling windows."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np

from rover_dynamics import observations as obs, predict, scores
from rover_replay.records import canonical, digest, seal
from . import catalog, encoding


def dataset(root, part, reading_seed):
    d = catalog.read(root, part)
    query = obs.Query(encoding.noisy(d.query.history, reading_seed), d.query.plan)
    return replace(d, query=query)


def run(root, folder, *, epochs=56, verify=False, progress=None):
    import torch
    from rover_dynamics import train, network, response, features
    from .network import READING_SEED

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    training = dataset(root, "fit", READING_SEED)
    dev = dataset(root, "dev", READING_SEED + 1)
    recipe = network.Recipe(epochs=epochs, batch=192, noise=0.0)
    prior, state, curve = train.fit(recipe, training, dev, progress=progress)
    best = min(curve, key=lambda x: x["objective"])
    weights = train.numeric(**state)
    population = train.numeric(mean=prior.mean, modes=prior.modes, noise=prior.noise)
    log = b"".join(canonical(v) + b"\n" for v in curve)
    code = [
        Path(m.__file__)
        for m in (train, network, response, features, predict, encoding)
    ]
    code.append(Path(__file__))
    meta = dict(
        format="local-response-1",
        scope="simulated-mobility",
        inputs="history-encoder-yaw-100ms",
        p=len(prior.mean),
        rank=prior.modes.shape[-1],
        recipe=asdict(recipe),
        data={
            d.split: dict(manifest=d.manifest, episodes=len(d.query.plan))
            for d in (training, dev)
        },
        versions=dict(
            numpy=np.__version__, torch=str(torch.__version__), device="cpu", threads=1
        ),
        weights=digest(weights),
        population=digest(population),
        curve=digest(log),
        selected=best,
        reading_seed=READING_SEED,
        code={q.parent.name + "/" + q.name: digest(q.read_bytes()) for q in code},
    )
    for name, blob in (
        ("weights.npz", weights),
        ("population.npz", population),
        ("epochs.jsonl", log),
        ("model.json", canonical(meta) + b"\n"),
    ):
        path = folder / name
        if verify:
            if path.read_bytes() != blob:
                raise ValueError("refit comparison mismatch " + name)
        else:
            seal(path, blob)
    model = predict.Model.load(folder)
    error = scores.errors(model.predict(dev.query).path, dev.target.path)
    if any(
        abs(error[k].mean() - best[k]) > 2e-5
        for k in ("average_m", "yaw_rad", "position_m")
    ):
        raise ValueError("previous architecture export")
    return model.identity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--epochs", type=int, default=56)
    p.add_argument("--verify", action="store_true")

    def log(row):
        if row["epoch"] % 4 == 0:
            print(canonical(row).decode(), flush=True)

    print(run(**vars(p.parse_args()), progress=log))


if __name__ == "__main__":
    main()
