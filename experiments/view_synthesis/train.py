"""Fit small image models on training labels. Export plain NumPy coefficients."""

from __future__ import annotations
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from rover_replay.records import canonical, digest, natural
from . import learn, predict
from .dataset import INPUT, pack, read, writes


def recipe(kind, width, epochs, seed):
    if kind not in predict.KINDS:
        raise ValueError("image model kind")
    if kind == "linear":
        epochs, width = 0, 0
    else:
        natural(epochs, 1, 300)
        natural(width, 4, 128)
    return dict(
        kind=kind,
        width=width,
        epochs=epochs,
        seed=natural(seed, 1, 2**31 - 1),
        batch=4096,
        rate=0.003,
        penalty=0.12,
        columns=list(INPUT),
    )


def train(
    root, folder, design, *, device="cpu", threads=1, verify=False, progress=None
):
    torch.set_num_threads(natural(threads, 1, 32))
    torch.use_deterministic_algorithms(True)
    fit, train_id = read(root / "fit", "fit")
    dev, dev_id = read(root / "dev", "dev")
    sources = dict(fit=train_id, dev=dev_id)
    params, rows = learn.fit(design, fit, dev, device=device, progress=progress)
    kind = design["kind"]
    score = learn.evaluate(kind, params, dev)
    best = min(rows, key=lambda r: r["nll"])
    if any(abs(best[k] - v) > 5e-5 for k, v in score.items()):
        raise ValueError("inference reproduction")
    raw = pack(**params)
    history = canonical(rows)
    meta = dict(
        version=1,
        recipe=design,
        inputs=sources,
        sha256=digest(raw),
        history=digest(history),
        torch=str(torch.__version__),
        numpy=np.__version__,
        device=device,
        threads=threads,
        code={
            p.name: digest(p.read_bytes())
            for p in map(Path, (__file__, learn.__file__, predict.__file__))
        },
        selected=best,
        replayed=score,
    )
    writes(folder / "parameters.npz", raw, verify)
    writes(folder / "epochs.json", history, verify)
    writes(folder / "model.json", canonical(meta), verify)
    model = predict.Model.load(folder, expected=sources)
    if model.identity != digest(canonical(meta)):
        raise ValueError("image model changed")
    return dict(identity=model.identity, selected=best)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("points", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("kind", choices=predict.KINDS)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--seed", type=int, default=2909)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    design = recipe(a.kind, a.width, a.epochs, a.seed)
    start = time.perf_counter()
    result = train(
        a.points,
        a.output,
        design,
        device=a.device,
        threads=a.threads,
        verify=a.verify,
        progress=lambda r: print(canonical(r).decode(), flush=True),
    )
    print(
        canonical(dict(seconds=time.perf_counter() - start, **result)).decode(),
        flush=True,
    )


if __name__ == "__main__":
    main()
