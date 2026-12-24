"""Train and independently reconstruct rolling camera response weights."""

from __future__ import annotations
import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from rover_dynamics import motion as M, network as core, scores
from rover_replay.records import canonical, digest, seal
from wheel_localization.model import numeric
from response_study import predict as common, kernels
from . import (
    samples as T,
    window,
    features as F,
    network as N,
    predict as P,
    response,
    record,
)


def code():
    refs = (M, core, scores, common, kernels, T, window, F, N, P, response)
    result = {m.__name__: digest(Path(m.__file__).read_bytes()) for m in refs}
    result["train"] = digest(Path(__file__).read_bytes())
    return result


@torch.no_grad()
def measure(net, validation):
    pieces = []
    for start in range(0, len(validation.path), 256):
        ex = validation.take(slice(start, start + 256))
        v, dist, velocity = ex.errors(net)
        values = torch.stack(
            (dist[:, 19], dist.mean(1), dist[:, -1], velocity.mean(1)), axis=1
        )
        pieces.append((values, v))
    summary = torch.cat([x[0] for x in pieces]).mean(0).cpu().tolist()
    if not np.isfinite(summary).all():
        raise ValueError("invalid validation score")
    return summary, torch.cat([x[1] for x in pieces])


def fit(kind, cfg, data, dev, device="cpu", progress=None):
    train = N.Batch.build(data, device)
    validation = N.Batch.build(dev, device)
    n = len(train.history)
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    net = N.Predictor(kind).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=cfg.lr * 0.05
    )
    best = float("inf")
    log = []
    for epoch in range(1, cfg.epochs + 1):
        order = rng.permutation(n)
        total = torch.zeros((), device=device)
        for start in range(0, n, cfg.batch):
            ids = order[start : start + cfg.batch]
            optimizer.zero_grad(set_to_none=True)
            loss = train.take(ids).objective(net)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 0.65, error_if_nonfinite=True
            )
            optimizer.step()
            total = total + loss.detach() * len(ids)
        schedule.step()
        result, v = measure(net, validation)
        log.append(
            dict(
                epoch=epoch,
                objective=result[0],
                mean=result[1],
                after_zero=result[2],
                local=result[3],
                loss=float(total.item() / n),
            )
        )
        if result[0] < best:
            best = result[0]
            weights = net.arrays()
            reference = v.detach().cpu().numpy().copy()
        if progress:
            progress(log[-1])
    return weights, log, reference


def check(model, validation, chosen, oracle):
    h = validation.history()
    predictions = []
    for i in range(0, len(validation.path), 128):
        sl = slice(i, i + 128)
        y = model.condition(h.take(sl)).predict(validation.plan[sl])
        predictions.append(y.twist)
    v = np.concatenate(predictions)
    data = scores.errors(M.integrate(v), validation.path)
    score = float((data["position_m"] + 0.4 * data["yaw_rad"]).mean())
    diff = float(abs(v - oracle).max())
    if (
        not np.isfinite(diff)
        or diff > 3.0e-5
        or abs(score - chosen["objective"]) > 3.0e-6
    ):
        raise ValueError("different numerical implementation")
    return diff


def train(root, out, name, *, pilot=False, verify=False, device="cpu"):
    start = perf_counter()

    def progress(row):
        if row["epoch"] <= 2 or row["epoch"] % 4 == 0:
            print(
                name,
                row["epoch"],
                round(row["objective"], 7),
                round(perf_counter() - start, 1),
                flush=True,
            )

    data = T.load(root, ("fit-00", "fit-06") if pilot else record.TRAIN, pilot=pilot)
    dev = T.load(root, ("dev",), pilot=pilot)
    if (data.method, data.selection) != (dev.method, dev.selection):
        raise ValueError("wrong development observer")
    recipe = N.Recipe(epochs=3, batch=2) if pilot else N.Recipe()
    state, log, reference = fit(name, recipe, data, dev, device, progress)
    chosen = min(log, key=lambda r: r["objective"])
    delta = check(P.Model(name, state), dev, chosen, reference)
    raw = numeric(state)
    curve = canonical(log) + b"\n"
    metadata = dict(
        format="camera-response-model-1",
        pilot=pilot,
        scope="synthetic",
        architecture=name,
        code=code(),
        device=device,
        numpy=np.__version__,
        torch=str(torch.__version__),
        recipe=asdict(recipe),
        selection=data.selection,
        method=data.method,
        inputs={**data.keys, **dev.keys},
        best=chosen,
        epochs=digest(curve),
        weights=digest(raw),
        error=delta,
    )
    for suffix, blob in (
        ("parameters.npz", raw),
        ("epochs.json", curve),
        ("model.json", canonical(metadata) + b"\n"),
    ):
        path = out / name / suffix
        if verify:
            if path.read_bytes() != blob:
                raise ValueError("different learned response")
        else:
            seal(path, blob)
    model = P.Model.load(out, name, pilot=pilot, selection=data.selection)
    check(model, dev, chosen, reference)
    return model.key


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("samples", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("models", choices=F.KINDS, nargs="+")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(a.device == "cpu")
    for model in a.models:
        print(
            model,
            train(
                a.samples,
                a.output,
                model,
                device=a.device,
                pilot=a.pilot,
                verify=a.verify,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
