"""Refit the same bounded temporal gate with fewer image measurements."""

from __future__ import annotations
from pathlib import Path
import argparse
from dataclasses import asdict
from time import perf_counter

import torch
import numpy as np
from rover_replay.records import digest, canonical, seal
from wheel_localization import model as W
from . import train as T, cohort as C, lean as L, fusion as F


def train(
    data, dev, observer, folder, name, *, pilot=False, verify=False, device="cpu"
):
    cfg = T.Recipe(epochs=3, batch=4) if pilot else T.Recipe()
    start = perf_counter()

    def progress(row):
        if row["epoch"] % 4 == 0:
            print(
                name,
                row["epoch"],
                round(row["objective"], 6),
                round(perf_counter() - start, 2),
                flush=True,
            )

    weights, log, check = T.fit(
        F.PRIMARY,
        cfg,
        L.narrow(data, name),
        L.narrow(dev, name),
        observer,
        device=device,
        report=progress,
    )
    raw = W.numeric(weights)
    curve = canonical(log) + b"\n"
    sources = {**data.identities, **dev.identities}
    code = C.code()
    for k, f in (("train", T.__file__), ("lean", L.__file__), ("fit", __file__)):
        code[k] = digest(Path(f).read_bytes())
    record = (
        canonical(
            dict(
                format="reduced-gate-1",
                scope="synthetic",
                method=name,
                pilot=pilot,
                device=device,
                recipe=asdict(cfg),
                local=observer.key,
                torch=str(torch.__version__),
                numpy=np.__version__,
                sources=sources,
                code=code,
                weights=digest(raw),
                curve=digest(curve),
                check=check,
                selected=min(log, key=lambda r: r["objective"])["epoch"],
            )
        )
        + b"\n"
    )
    for fname, value in (
        ("coefficients.npz", raw),
        ("epochs.json", curve),
        ("model.json", record),
    ):
        path = folder / name / fname
        if verify:
            if path.read_bytes() != value:
                raise ValueError("different reduced model")
        else:
            seal(path, value)
    return L.load(folder, name, sources, pilot=pilot).key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "prior", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("methods", nargs="+", choices=L.OPTIONS)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    a = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(a.device == "cpu")
    obs = W.Model.load(a.prior, "mixed")
    data, dev, _ = C.training(a.archive, pilot=a.pilot)
    for m in a.methods:
        print(
            m,
            train(
                data,
                dev,
                obs,
                a.out,
                m,
                pilot=a.pilot,
                verify=a.verify,
                device=a.device,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
