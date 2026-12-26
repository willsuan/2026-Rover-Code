"""Fit paired view-specific and independent per-disk controls on identical hit IDs."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from study_io.opencv import serial

from ... import quality, quarry
from .. import FEATURES as DISK, fit as original, reliability, scan
from . import DEV, FEATURES, LIMIT, TRAIN, projection


def source(study):
    import _surface_checks

    previous, chosen, key = original.load(study)
    base = Path(__file__).parent
    code = {
        file: digest((base / file).read_bytes())
        for file in ("__init__.py", "projection.py", "fit.py", "PROTOCOL.md")
    }
    return previous[chosen], dict(
        parent=key,
        profile=chosen,
        opencv=serial(),
        module=digest(Path(_surface_checks.__file__).read_bytes()),
        code=code,
    )


def examples(seed, prior):
    if seed not in TRAIN + DEV:
        raise ValueError("unexpected fitting site")
    surface, reference = scan.reconstruct(seed, labels=False)
    original_score = prior.predict(surface.features)
    terrain = quarry.terrain(seed)
    rng = np.random.default_rng([41791, seed])
    data, groups = [], []
    for query in projection.views(reference.poses):
        mapped = scan.render(surface, query.camera_from_map)
        hits = np.flatnonzero(mapped.support)
        indices = np.sort(rng.choice(len(hits), min(LIMIT, len(hits)), replace=False))
        pixels = hits[indices]
        winner = mapped.winner.ravel()[pixels]
        disk = surface.features[winner]
        view = projection.features(
            surface, original_score, mapped, query.camera_from_map, quarry.CAMERA
        )[indices]
        _, truth = quarry.picture(terrain, quarry.CAMERA, query.pose)
        valid = quality.good(mapped.disparity.ravel()[pixels], truth.ravel()[pixels])
        data.append(np.column_stack((disk, view, valid)))
        groups.append(
            dict(
                index=query.index,
                count=len(indices),
                pixels_sha256=digest(pixels.astype("<i8").tobytes()),
                errors=int((~valid).sum()),
            )
        )
    samples = np.concatenate(data)
    print("terrain", seed, len(samples), flush=True)
    return samples, dict(seed=seed, groups=groups, sha256=digest(samples.tobytes()))


def collect(seeds, prior):
    arrays, records = zip(*(examples(seed, prior) for seed in seeds), strict=True)
    samples = np.concatenate(arrays)
    n = len(FEATURES)
    if len(DISK) != n or samples.shape[1] != 2 * n + 1:
        raise ValueError("unmatched input budget")
    values = {
        "retrained": (samples[:, :n], samples[:, -1]),
        "view": (samples[:, n:-1], samples[:, -1]),
    }
    return values, list(records)


def load(study):
    path = study / "views" / "model.json"
    if path.stat().st_size > 400000:
        raise ValueError("oversize view model")
    raw = path.read_bytes()
    info = parse(raw)
    prior, base = source(study)
    if (
        info["source"] != base
        or info["features"] != list(FEATURES)
        or info["disk"] != list(DISK)
        or canonical(info) != raw
        or set(info["models"]) != {"retrained", "view"}
    ):
        raise ValueError("different view study")
    for name, seeds in (("training", TRAIN), ("validation", DEV)):
        if [row["seed"] for row in info[name]] != list(seeds):
            raise ValueError("incorrect terrain split")
        for row in info[name]:
            if [g["index"] for g in row["groups"]] != [
                3,
                11,
                19,
                27,
                35,
                43,
                15,
                40,
            ] or any(not 0 < g["count"] <= LIMIT for g in row["groups"]):
                raise ValueError("incorrect view queries")
    result = {"prior": prior}
    for method, record in info["models"].items():
        selected = reliability.selected(record["losses"])
        if selected != record["selected"]:
            raise ValueError("unexpected model selection")
        result[method] = reliability.Model(
            selected,
            {k: np.asarray(v, np.float32) for k, v in record["weights"].items()},
        )
    return result, digest(raw)


def train(study):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    prior, base = source(study)
    x, train_info = collect(TRAIN, prior)
    y, dev_info = collect(DEV, prior)
    models = {}
    for method in ("retrained", "view"):
        candidates, losses = reliability.fit(x[method], y[method])
        chosen = reliability.selected(losses)
        models[method] = dict(
            selected=chosen, losses=losses, weights=candidates[chosen].export()
        )
        print(method, chosen, {k: min(v) for k, v in losses.items()}, flush=True)
    info = dict(
        source=base,
        features=list(FEATURES),
        disk=list(DISK),
        training=train_info,
        validation=dev_info,
        models=models,
        torch=str(torch.__version__),
        numpy=np.__version__,
    )
    if source(study)[1] != base:
        raise ValueError("view provenance changed")
    seal(study / "views" / "model.json", canonical(info))
    print("model", load(study)[1])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "study", type=Path, help="directory holding the earlier disk model"
    )
    train(parser.parse_args().study)


if __name__ == "__main__":
    main()
