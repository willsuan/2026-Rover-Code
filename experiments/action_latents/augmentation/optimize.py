"""Keep the original fitter and three seeds fixed while changing the training table."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

from rover_replay.records import canonical, digest, parse, seal
from .. import corpus, fit, forecast, table
from ..imagine import joint_train
from . import variations as v

JOINT = "4d4b6ae79bc7b3025d522492ccf4ab602c46011a3d044be639f8c030e2b8d116"
PRIMARY = "462980696e02bb7885f2052ccaa308bca6c6eb4f83e3e41e4be96995c130c6d1"
JOINT_RECORD = "d3eff2d0933da8a5352a90282e0231b7238c122cde4651782e1541e2040ce0ae"
LOCKS = Path(__file__).resolve().parents[1] / "locks"
ARMS = ("original", *v.METHODS)


def sources():
    return {
        key: digest((Path(__file__).parent / key).read_bytes())
        for key in (
            "variations.py",
            "optimize.py",
            "../imagine/sample.py",
            "../imagine/distances.py",
            "../forecast.py",
        )
    }


def references():
    for key, name in (
        (JOINT_RECORD, "joint.json"),
        (joint_train.SELECTION, "views.json"),
    ):
        if digest((LOCKS / name).read_bytes()) != key:
            raise ValueError("changed camera selection")
    locked = forecast.lock(LOCKS / "primary.json", PRIMARY)
    return {name: locked[name] for name in fit.ENSEMBLE}


def run(root, parent, joint, output, model, *, pilot=False, verify=False):
    original = references()
    if not pilot and model != JOINT:
        raise ValueError("expected the locked generator")
    t0 = perf_counter()
    base, scales, recipe = joint_train.read(parent, joint, model, pilot=pilot)
    train, dev = (table.load(root, part) for part in ("fit", "dev"))
    if (
        train.hashes != recipe["fit"]
        or dev.hashes != recipe["development"]
        or [len(train), len(dev)] != recipe["counts"]
    ):
        raise ValueError("navigation and generator populations differ")
    epochs = 2 if pilot else 24
    batch = 64
    if len(train) % batch:
        raise ValueError("complete batches required")
    banks = v.prepare(root, train, base, scales)
    manifest = dict(
        version="training-views-1",
        pilot=pilot,
        model=model,
        code=sources(),
        primary=PRIMARY,
        train=train.hashes,
        dev=dev.hashes,
        epochs=epochs,
        batch=batch,
        variants={key: v.bytes_hash(rows) for key, rows in banks.items()},
        schedules={},
        models=dict(original=original),
    )
    timing = dict(prepare=perf_counter() - t0, fits={})
    print("Training cameras prepared", round(timing["prepare"], 2), flush=True)
    for method in v.METHODS:
        members = {}
        for seed in fit.ENSEMBLE:
            start = perf_counter()
            augmented = v.FitTable.create(
                train, banks, method, epochs, fit.random_seed(seed)
            )
            key, best = fit.fit(
                augmented,
                dev,
                output / method,
                seed,
                batch=batch,
                epochs=epochs,
                verify=verify,
            )
            schedule = augmented.finish()
            if manifest["schedules"].setdefault(seed, schedule) != schedule:
                raise ValueError("unpaired augmentation")
            seconds = perf_counter() - start
            members[seed] = key
            timing["fits"][method + "." + seed] = seconds
            print(
                method, seed, best["epoch"], best["dev"], round(seconds, 2), flush=True
            )
        manifest["models"][method] = members
    data = canonical(manifest)
    corpus.write_once(output / "manifest" / "fit.json", data, verify)
    read(output, digest(data), pilot=pilot)
    return digest(data), timing


def read(folder, expected, *, pilot=False):
    raw = (folder / "manifest" / "fit.json").read_bytes()
    info = parse(raw)
    if (
        canonical(info) != raw
        or digest(raw) != expected
        or info["version"] != "training-views-1"
        or info["pilot"] is not pilot
        or info["code"] != sources()
        or info["primary"] != PRIMARY
        or not pilot
        and info["model"] != JOINT
        or info["models"]["original"] != references()
        or set(info["models"]) != set(ARMS)
        or set(info["schedules"]) != set(fit.ENSEMBLE)
        or info["batch"] != 64
        or info["epochs"] != (2 if pilot else 24)
        or set(info["variants"]) != set(v.SIZES)
    ):
        raise ValueError("wrong matched comparison")
    for key in v.METHODS:
        models = info["models"][key]
        if set(models) != set(fit.ENSEMBLE):
            raise ValueError("incomplete comparison")
        for name, signature in models.items():
            _, _, desc, _ = fit.load(folder / key, name, expected=signature)
            recipe = desc["recipe"]
            if (
                recipe["batch"] != info["batch"]
                or recipe["epochs"] != info["epochs"]
                or recipe["fit"] != info["train"]
                or recipe["dev"] != info["dev"]
                or not pilot
                and recipe["groups"] != [6144, 1024]
            ):
                raise ValueError("unexpected member")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "parent", "joint", "dest"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--model", default=JOINT)
    parser.add_argument("--timing", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--verify", action="store_true")
    a = parser.parse_args()
    fit.configure("cpu")
    identity, timing = run(
        a.root, a.parent, a.joint, a.dest, a.model, pilot=a.pilot, verify=a.verify
    )
    if a.timing:
        seal(a.timing, canonical(timing))
    print(identity, flush=True)


if __name__ == "__main__":
    main()
