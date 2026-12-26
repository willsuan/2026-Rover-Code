"""Fit matched 19-channel confidence estimators from procedural source maps."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, parse, seal

from ... import quality, quarry
from .. import reliability
from ..consensus import queries, fit as mixtures
from ..views import fit as views
from . import DEV, FITTED, LIMIT, TRAIN, evidence, survey


def source(study):
    import _ray_visibility

    previous, view_hash = views.load(study)
    depth, depth_hash = mixtures.load(study / "consensus")
    folder = Path(__file__).parent
    identity = dict(
        view=view_hash,
        depth=depth_hash,
        module=digest(Path(_ray_visibility.__file__).read_bytes()),
        code={
            name: digest((folder / name).read_bytes())
            for name in (
                "__init__.py",
                "fit.py",
                "evidence.py",
                "survey.py",
                "PROTOCOL.md",
                "visibility.cpp",
                "../consensus/compare.py",
            )
        },
    )
    return previous, depth, identity


def examples(seed, previous, depth):
    if seed not in TRAIN + DEV:
        raise ValueError("unexpected training site")
    scene, ref = survey.reconstruct(seed, previous["prior"])
    terrain = quarry.terrain(seed)
    rng = np.random.default_rng([4817, seed])
    rows = []
    groups = []
    for query in queries.requested(terrain, ref.poses[0]):
        data = evidence.inspect(scene, query.camera_from_map, previous["view"], depth)
        if data is None:
            continue
        n = len(data.indices)
        chosen = np.sort(rng.choice(n, min(LIMIT, n), replace=False))
        ids = data.indices[chosen]
        samples = [data.inputs[k][chosen] for k in FITTED]
        prediction = data.estimates["robust"][chosen]
        _, truth = quarry.picture(terrain, quarry.CAMERA, query.pose)
        valid = quality.good(prediction, truth.ravel()[ids])
        rows.append(np.column_stack((*samples, valid)))
        groups.append(
            dict(
                index=query.index,
                eligible=n,
                samples=len(ids),
                errors=int((~valid).sum()),
                ids=digest(ids.astype("<i8").tobytes()),
            )
        )
    if not rows:
        raise ValueError("no training rays")
    result = np.concatenate(rows)
    print("site", seed, len(rows), "queries", len(result), "samples", flush=True)
    return result, dict(seed=seed, groups=groups, sha256=digest(result.tobytes()))


def collect(seeds, previous, depth):
    data, groups = zip(
        *(examples(seed, previous, depth) for seed in seeds), strict=True
    )
    sample = np.concatenate(data)
    parts = np.split(sample[:, :-1], len(FITTED), axis=1)
    return {
        k: (part, sample[:, -1]) for k, part in zip(FITTED, parts, strict=True)
    }, list(groups)


def load(study):
    path = study / "visibility" / "model.json"
    if path.stat().st_size > 500000:
        raise ValueError("oversize visibility model")
    raw = path.read_bytes()
    doc = parse(raw)
    previous, depth, original = source(study)
    if (
        canonical(doc) != raw
        or doc["source"] != original
        or set(doc["models"]) != set(FITTED)
    ):
        raise ValueError("changed visibility identities")
    for name, seeds in (("training", TRAIN), ("validation", DEV)):
        if [row["seed"] for row in doc[name]] != list(seeds):
            raise ValueError("changed visibility split")
        for row in doc[name]:
            ids = [g["index"] for g in row["groups"]]
            if (
                not ids
                or sorted(set(ids)) != ids
                or min(ids) < 0
                or max(ids) > 2
                or any(
                    not 0 <= g["errors"] <= g["samples"] == min(LIMIT, g["eligible"])
                    or not g["samples"]
                    for g in row["groups"]
                )
            ):
                raise ValueError("changed visibility examples")
    models = {}
    for method, record in doc["models"].items():
        selected = reliability.selected(record["losses"])
        if selected != record["selected"]:
            raise ValueError("changed visibility selection")
        models[method] = reliability.Model(
            selected,
            {k: np.asarray(v, np.float32) for k, v in record["weights"].items()},
        )
    return previous, depth, models, digest(raw)


def train(study):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    previous, depth, original = source(study)
    x, training = collect(TRAIN, previous, depth)
    y, validation = collect(DEV, previous, depth)
    models = {}
    for name in FITTED:
        candidates, losses = reliability.fit(x[name], y[name])
        selected = reliability.selected(losses)
        print(name, selected, {k: min(v) for k, v in losses.items()}, flush=True)
        models[name] = dict(
            selected=selected, losses=losses, weights=candidates[selected].export()
        )
    if original != source(study)[2]:
        raise ValueError("visibility source changed")
    info = dict(
        source=original,
        training=training,
        validation=validation,
        models=models,
        torch=str(torch.__version__),
        numpy=np.__version__,
    )
    seal(study / "visibility" / "model.json", canonical(info))
    print("model", load(study)[-1], flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="surface model directory")
    train(parser.parse_args().study)


if __name__ == "__main__":
    main()
