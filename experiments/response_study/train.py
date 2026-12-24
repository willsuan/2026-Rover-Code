"""Freeze a response model and prove numerical agreement on every dev state."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import argparse
import io

import numpy as np

from rover_replay.records import canonical, digest, natural, seal
from rover_dynamics.observations import Query
from . import catalog, drives, encoding, estimate, kernels, predict


def compare(model, development, reference, row):
    from .network import READING_SEED

    q = development.query
    data = Query(encoding.noisy(q.history, READING_SEED + 1), q.plan)
    values = []
    predictions = []
    for i in range(0, len(q.plan), 128):
        result = model.predict(data.take(slice(i, i + 128)))
        values.append(result.fields)
        predictions.append(result.path)
    fields = np.concatenate(values)
    path = np.concatenate(predictions)
    error = path[:, 19] - development.target.path[:, 19]
    yaw = np.abs(np.arctan2(np.sin(error[:, 2]), np.cos(error[:, 2])))
    objective = float(np.mean(np.linalg.norm(error[:, :2], axis=1) + 0.4 * yaw))
    deviation = float(np.max(abs(reference - fields)))
    if (
        not np.isfinite(deviation)
        or deviation > 3e-5
        or abs(objective - row["objective"]) > 5e-6
    ):
        raise ValueError("incompatible numerical response export")
    return deviation


def run(root, folder, cfg, *, threads=1, device="cpu", verify=False, progress=None):
    import torch
    from . import network
    from rover_dynamics import motion, observations, network as core

    natural(threads, 1, 32)
    if device not in {"cpu", "cuda"}:
        raise ValueError("training target")
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(device == "cpu")
    start = perf_counter()
    data = {k: catalog.read(root, k) for k in ("fit", "dev")}

    def log(row):
        if progress and (row["epoch"] % 4 == 0 or row["epoch"] in (1, cfg.epochs)):
            progress(
                f"{cfg.kind} {row['epoch']}/{cfg.epochs} {row['objective']:.7f} in {perf_counter() - start:.1f}s"
            )

    state, curve, reference = network.fit(
        data["fit"], data["dev"], cfg, device=device, progress=log
    )
    chosen = min(curve, key=lambda x: x["objective"])
    buf = io.BytesIO()
    np.savez(buf, **state)
    raw = buf.getvalue()
    log_data = b"".join(canonical(row) + b"\n" for row in curve)
    files = [
        Path(k.__file__)
        for k in (
            catalog,
            drives,
            kernels,
            estimate,
            predict,
            encoding,
            network,
            motion,
            observations,
            core,
        )
    ]
    files.append(Path(__file__))
    meta = dict(
        format="rolling-response-1",
        scope="synthetic",
        config=asdict(cfg),
        environment=dict(
            torch=str(torch.__version__),
            numpy=np.__version__,
            threads=threads,
            device=device,
        ),
        selected=chosen,
        data={k: v.manifest for k, v in data.items()},
        sha256=digest(raw),
        curve=digest(log_data),
        code={p.parent.name + "/" + p.name: digest(p.read_bytes()) for p in files},
    )
    info = canonical(meta) + b"\n"
    model = predict.Model(cfg.kind, cfg.width, state, digest(info))
    compare(model, data["dev"], reference, chosen)
    for name, x in (
        ("parameters.npz", raw),
        ("training.jsonl", log_data),
        ("model.json", info),
    ):
        path = folder / name
        if verify:
            if path.read_bytes() != x:
                raise ValueError("different training artifact " + name)
        else:
            seal(path, x)
    exported = predict.Model.load(folder, expected=model.identity)
    delta = compare(exported, data["dev"], reference, chosen)
    return dict(identity=exported.identity, selected=chosen, maximum_difference=delta)


def main():
    from .network import Config

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("kind", choices=encoding.KINDS)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--epochs", type=int, default=56)
    p.add_argument("--batch", type=int, default=192)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    r = run(
        a.root,
        a.out,
        Config(a.kind, width=a.width, epochs=a.epochs, batch=a.batch),
        device=a.device,
        threads=a.threads,
        verify=a.verify,
        progress=lambda s: print(s, flush=True),
    )
    print(canonical(r).decode())


if __name__ == "__main__":
    main()
