"""Refit the same compact occupancy network with and without color."""

from __future__ import annotations
import argparse
from pathlib import Path
from dataclasses import asdict
import torch
import numpy as np
from rover_replay.records import canonical, digest
from grasp_revisit.recording import save
from low_obstacles import train as T
from wheel_localization.model import numeric
from . import data as D, model as M


def fit(src, folder, variant, *, pilot=False, verify=False, device="cpu"):
    train = D.load(src, D.A.FIT, pilot)
    dev = D.load(src, ("dev",), pilot)
    D.separate(train, dev)
    cfg = T.Recipe(epochs=8, batch=12) if pilot else T.Recipe()
    model, history, error = T.learn(
        D.Learning(train, variant),
        D.Learning(dev, variant),
        cfg,
        "distance",
        device=device,
    )
    logs = canonical(history) + b"\n"
    weights = numeric(model.weights)
    keys = {**train.keys, **dev.keys}
    data = dict(
        format="burst-reader-1",
        scope="synthetic",
        variant=variant,
        pilot=pilot,
        device=device,
        recipe=asdict(cfg),
        inputs=keys,
        reader=M.identity(),
        trainer={
            k: digest(Path(p).read_bytes())
            for k, p in (
                ("loader", D.__file__),
                ("fit", __file__),
                ("training", T.__file__),
            )
        },
        numpy=np.__version__,
        torch=str(torch.__version__),
        usable={
            k: int(v.arrays["valid"].sum())
            for k, v in (("training", train), ("development", dev))
        },
        best=min(history, key=lambda x: x["loss"]),
        comparison=error,
        log=digest(logs),
        weights=digest(weights),
    )
    for k, v in (
        ("weights.npz", weights),
        ("epochs.json", logs),
        ("model.json", canonical(data) + b"\n"),
    ):
        save(folder / variant / k, v, verify)
    return M.Reader.load(folder, variant, pilot=pilot, keys=keys).key


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "folder"):
        p.add_argument(k, type=Path)
    p.add_argument("variants", choices=M.VARIANTS, nargs="+")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(a.device == "cpu")
    for variant in a.variants:
        print(
            variant,
            fit(
                a.source,
                a.folder,
                variant,
                pilot=a.pilot,
                verify=a.verify,
                device=a.device,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
