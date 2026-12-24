"""Reproject the original terrain fitting observations with a new motion model."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from terrain_forecast import dataset, observer
from .predict import Model


def run(root, motion, cache, output, *, verify=False, progress=None):
    predictor = Model.load(motion)
    if predictor.kind != "hybrid":
        raise ValueError("expected hybrid motion model")
    key = dataset.build(root, "fit", cache, predictor, verify=verify, progress=progress)
    data = dataset.load(cache, "fit")
    if data.base_model != predictor.identity or data.fingerprint != key:
        raise ValueError("inconsistent terrain fit cache")
    if verify:
        reference = observer.Linear.load(output, base_model=predictor.identity)
        with TemporaryDirectory() as tmp:
            exported = observer.export_linear(data, Path(tmp) / "check")
            if exported.identity != reference.identity:
                raise ValueError("terrain correction changed")
    else:
        exported = observer.export_linear(data, output)
    return dict(cache=key, model=exported.identity)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "motion", "cache", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--verify", action="store_true")

    def show(n, k):
        if n % 1024 == 0 or n == k:
            print(f"terrain observations {n}/{k}", flush=True)

    print(run(**vars(p.parse_args()), progress=show))


if __name__ == "__main__":
    main()
