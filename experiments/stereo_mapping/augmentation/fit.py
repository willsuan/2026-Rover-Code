"""Fit equal-size, paired training sets and seal all six learned heads together."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import os

import cv2 as cv
import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from stereo_odometry import motion, sparse
from stereo_quality import data, matcher
from study_io.opencv import serial
from .. import collect, filter, memory, quality, quarry, rays, synthetic
from . import ARMS, DEV, ENVIRONMENTS, LENGTH, STARTS, TRAIN, Timer, inference, scenes


def identity():
    here = Path(__file__).parent
    sources = (
        "__init__.py",
        "scenes.py",
        "inference.py",
        "fit.py",
        "compare.py",
        "PROTOCOL.md",
        "../train.py",
    )
    return dict(
        parent=synthetic.identity(),
        dependencies={
            module.__name__: digest(Path(module.__file__).read_bytes())
            for module in (motion, sparse, data, matcher)
        },
        augmentation={name: digest((here / name).read_bytes()) for name in sources},
    )


def checks():
    variables = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    )
    if any(os.environ.get(key) != "1" for key in variables):
        raise ValueError("set the four host thread limits to one")
    return serial()


def matched(observations, pairs, truth, rng):
    """Only the projected supports and RNG may influence sample selection."""
    if len(observations) != len(ARMS) or len(pairs) != len(ARMS):
        raise ValueError("paired observations required")
    mask = np.zeros((len(ARMS), truth.size), bool)
    for row, item in zip(mask, observations, strict=True):
        if item.features is None:
            return None, None
        row[item.features.indices] = True
    ids = np.flatnonzero(mask.all(axis=0))
    if not len(ids):
        return None, None
    if len(ids) > collect.SAMPLES:
        ids = np.sort(rng.choice(ids, size=collect.SAMPLES, replace=False))
    values = []
    for item, pair in zip(observations, pairs, strict=True):
        f = item.features
        selected = f.data[np.searchsorted(f.indices, ids)]
        values.append(
            np.column_stack((selected, pair.right.ravel()[ids], truth.ravel()[ids]))
        )
    return ids, np.stack(values, axis=1)


def donors(seed):
    if seed not in TRAIN + DEV:
        raise ValueError("unexpected training terrain")
    rank = (TRAIN + DEV).index(seed)
    cv.setRNGSeed(collect.SEED)
    rng = np.random.default_rng([seed, collect.SEED])
    field = quarry.terrain(seed)
    groups = []
    rows = []
    for k, start in enumerate(STARTS):
        intervention = ENVIRONMENTS[1 + (rank + k) % 3]
        histories = None
        for frame in scenes.sequence(field, seed, start, test=False):
            pairs = (
                frame.capture("clean").pair,
                frame.capture(intervention, spatial=False).pair,
                frame.capture(intervention).pair,
            )
            if histories is None:
                histories = [memory.update(pair, None) for pair in pairs]
                continue
            observations = [
                inference.observe(history, pair.left)
                for history, pair in zip(histories, pairs, strict=True)
            ]
            ids, x = matched(observations, pairs, frame.right.disparity, rng)
            if ids is None:
                groups.append(
                    dict(
                        index=frame.index,
                        intervention=intervention,
                        samples=0,
                        lost=[o.refusal for o in observations],
                    )
                )
            else:
                groups.append(
                    dict(
                        index=frame.index,
                        intervention=intervention,
                        samples=len(ids),
                        pixels=digest(ids.astype("<i4").tobytes()),
                    )
                )
                rows.append(x)
            histories = [
                memory.update(pair, item.step)
                for pair, item in zip(pairs, observations, strict=True)
            ]
    values = np.concatenate(rows)
    print("site", seed, "paired rays", len(values), flush=True)
    return values, dict(seed=seed, groups=groups, sha256=digest(values.tobytes()))


def training_data(seeds):
    rows, metadata = zip(*(donors(seed) for seed in seeds), strict=True)
    return np.concatenate(rows), list(metadata)


def balanced(rows, arm):
    """Select n clean rays followed by n matching repeat or augmented rays."""
    if rows.ndim != 3 or rows.shape[1:] != (len(ARMS), len(rays.INPUT) + 2):
        raise ValueError("invalid training samples")
    return np.concatenate((rows[:, 0], rows[:, ARMS.index(arm)]))


def train_all(output):
    import torch
    from .. import train

    opencv = checks()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    source = identity()
    start = Timer.start()
    rows, training = training_data(TRAIN)
    dev, validation = training_data(DEV)
    clocks = dict(generate_and_extract=start.milliseconds())
    validation_set = dev.reshape(-1, dev.shape[-1])
    bundle = dict(
        version=1,
        code=source,
        columns=list(rays.INPUT),
        training=training,
        validation=validation,
        samples_per_arm=2 * len(rows),
        selection_samples=len(validation_set),
        torch=str(torch.__version__),
        numpy=np.__version__,
        opencv=opencv,
        arms={},
    )
    a = validation_set[:, :-2]
    for arm in ARMS:
        start = Timer.start()
        train_set = balanced(rows, arm)
        x = train_set[:, :-2]
        appearance, loss = train.fit(
            "temporal", (x, train_set[:, -2]), (a, validation_set[:, -2])
        )
        geometry, risk = quality.fit((x, train_set[:, -1]), (a, validation_set[:, -1]))
        clocks[arm] = start.milliseconds()
        bundle["arms"][arm] = dict(
            appearance=appearance.export(),
            geometry=geometry.export(),
            epochs=dict(image=loss, geometry=risk),
        )
        print(arm, "validation", min(loss), min(risk), flush=True)
        del train_set, x
    if source != identity():
        raise ValueError("training sources changed")
    seal(output / "model.json", canonical(bundle))
    _, key = load(output)
    seal(output / "fit-time.json", canonical(dict(model=key, milliseconds=clocks)))
    print("model", key, flush=True)


def sample_count(entries, seeds):
    if [entry["seed"] for entry in entries] != list(seeds):
        raise ValueError("wrong site partition")
    expected = [start + j for start in STARTS for j in range(1, LENGTH)]
    count = 0
    for entry in entries:
        groups = entry["groups"]
        if [group["index"] for group in groups] != expected:
            raise ValueError("unpaired training schedule")
        for group in groups:
            n = group["samples"]
            if type(n) is not int or not 0 <= n <= collect.SAMPLES:
                raise ValueError("invalid per-interval budget")
            count += n
    if not count:
        raise ValueError("empty sample budget")
    return count


def load(output):
    path = output / "model.json"
    if path.stat().st_size > 1_000_000:
        raise ValueError("oversize augmentation model")
    raw = path.read_bytes()
    info = parse(raw)
    if (
        canonical(info) != raw
        or info.get("version") != 1
        or info.get("code") != identity()
        or info.get("columns") != list(rays.INPUT)
        or set(info["arms"]) != set(ARMS)
        or info["samples_per_arm"] != 2 * sample_count(info["training"], TRAIN)
        or info["selection_samples"] != 3 * sample_count(info["validation"], DEV)
    ):
        raise ValueError("unexpected augmentation identity")

    def model(entry):
        appearance = entry["appearance"]
        if appearance["kind"] != "temporal":
            raise ValueError("temporal model expected")

        def weights(item):
            return {key: np.asarray(values, np.float32) for key, values in item.items()}

        return inference.Model(
            filter.Model("temporal", weights(appearance["weights"])),
            quality.Model(weights(entry["geometry"])),
        )

    return {key: model(info["arms"][key]) for key in ARMS}, digest(raw)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    train_all(parser.parse_args().output)


if __name__ == "__main__":
    main()
