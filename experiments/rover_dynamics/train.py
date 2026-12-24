"""Train a causal motion predictor from simulated drives and verify CPU replay."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import io
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from rover_replay.records import canonical, digest, seal

from .network import Adaptive, Recipe, augment, loss, samples, validation, KINDS
from .observations import dataset
from .predict import Model
from .response import Population


def export(model):
    mean, basis, scale = model.parameters_for_replay()
    state = dict(mean=mean, basis=basis, scale=scale)
    if model.kind != "linear":
        state.update(model.residual.state_dict())
    return {k: v.detach().cpu().numpy().copy() for k, v in state.items()}


def fit(recipe, training, dev, *, device="cpu", progress=None):
    if (
        training.split != "fit"
        or dev.split != "dev"
        or training.manifest == dev.manifest
    ):
        raise ValueError("independent fitting and development sets required")
    torch.manual_seed(recipe.seed)
    prior = Population.fit(training)
    t = samples(training, prior.lags, device)
    v = samples(dev, prior.lags, device)
    model = Adaptive(prior, kind=recipe.kind, width=recipe.width).to(device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=recipe.lr, weight_decay=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=recipe.epochs, eta_min=recipe.lr * 0.08
    )
    curve = []
    best = None
    state = None
    for epoch in range(1, recipe.epochs + 1):
        model.train()
        total = torch.zeros((), device=device)
        indices = torch.randperm(len(t.past), device=device)
        for idx in indices.split(recipe.batch):
            batch = augment(t.take(idx), recipe.mirror, recipe.noise)
            optimizer.zero_grad(set_to_none=True)
            objective = loss(model, batch)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += objective.detach() * len(idx)
        schedule.step()
        result = dict(
            epoch=epoch, train=float(total) / len(indices), **validation(model, v)
        )
        curve.append(result)
        if progress:
            progress(result)
        if best is None or result["objective"] < best["objective"]:
            best = result
            state = export(model)
    return prior, state, curve


def numeric(**arrays):
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def train(root, output, recipe, *, device="cpu", threads=2):
    if (
        type(threads) is not int
        or not 1 <= threads <= 32
        or device not in ("cpu", "cuda")
    ):
        raise ValueError("device or threads")
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(device == "cpu")
    start = perf_counter()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    training = dataset(root, "fit")
    dev = dataset(root, "dev")
    with (output / "epochs.jsonl").open("xb") as f:

        def report(msg):
            f.write(canonical(msg) + b"\n")
            f.flush()
            if msg["epoch"] == 1 or msg["epoch"] % 5 == 0:
                print(canonical(msg).decode(), flush=True)

        prior, state, curve = fit(recipe, training, dev, device=device, progress=report)
    params = dict(
        kind=recipe.kind,
        width=recipe.width,
        rank=prior.modes.shape[-1],
        p=len(prior.mean),
    )
    active = Model.from_state(**params, state=state)
    v = active.predict(dev.query)
    best = min(curve, key=lambda r: r["objective"])
    from .scores import errors

    metrics = errors(v.path, dev.target.path)
    for key in ("position_m", "yaw_rad", "average_m"):
        if abs(metrics[key].mean() - best[key]) > 2e-5:
            raise RuntimeError("replay disagrees with selected epoch")
    weights = numeric(**state)
    response = numeric(mean=prior.mean, modes=prior.modes, noise=prior.noise)
    meta = dict(
        format="local-response-1",
        scope="simulated-mobility",
        inputs="history-encoder-yaw-100ms",
        data={
            d.split: dict(manifest=d.manifest, episodes=len(d.query.plan))
            for d in (training, dev)
        },
        p=params["p"],
        rank=params["rank"],
        recipe=asdict(recipe),
        versions=dict(
            numpy=np.__version__,
            torch=str(torch.__version__),
            device=device,
            threads=threads,
        ),
        weights=digest(weights),
        population=digest(response),
        curve=digest((output / "epochs.jsonl").read_bytes()),
        selected=best,
    )
    seal(output / "weights.npz", weights)
    seal(output / "population.npz", response)
    seal(output / "model.json", canonical(meta) + b"\n")
    restored = Model.load(output)
    if not np.array_equal(restored.predict(dev.query).path, v.path):
        raise RuntimeError("reloaded model is inconsistent")
    print(
        canonical(
            dict(
                seconds=perf_counter() - start,
                selected=best,
                identity=restored.identity,
            )
        ).decode()
    )
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--kind", choices=KINDS, default="adaptive")
    p.add_argument("--seed", type=int, default=457)
    p.add_argument("--lr", type=float, default=0.004)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--noise", type=float, default=1.0)
    p.add_argument("--no-mirror", action="store_true")
    a = p.parse_args()
    recipe = Recipe(
        a.kind, a.width, a.epochs, a.batch, a.lr, a.seed, not a.no_mirror, a.noise
    )
    train(a.root, a.output, recipe, device=a.device, threads=a.threads)


if __name__ == "__main__":
    main()
