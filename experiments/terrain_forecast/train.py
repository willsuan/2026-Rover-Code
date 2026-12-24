"""Fit and export one shared wheel model. Keep matched siblings in one batch."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import io
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from rover_replay.records import canonical, digest, seal

from .dataset import load
from .network import Recipe, WheelModel, training, validation, reflect, loss
from .predict import Model


def fit(train_cases, dev_cases, recipe, *, device="cpu", progress=None):
    if (
        train_cases.split != "fit"
        or dev_cases.split != "dev"
        or train_cases.base_model != dev_cases.base_model
        or train_cases.fingerprint == dev_cases.fingerprint
    ):
        raise ValueError("independent splits on a common motion baseline required")
    torch.manual_seed(recipe.seed)
    train = training(train_cases, device)
    dev = training(dev_cases, device)
    model = WheelModel(recipe).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=recipe.step, weight_decay=0.002
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=recipe.epochs, eta_min=recipe.step * 0.075
    )
    score = None
    best = None
    results = []
    for epoch in range(1, recipe.epochs + 1):
        model.train()
        total = torch.zeros((), device=device)
        for idx in torch.randperm(train_cases.groups, device=device).split(
            recipe.groups
        ):
            batch = train.groups(idx)
            if recipe.mirror:
                batch = reflect(batch, torch.rand(len(idx), device=device) < 0.5)
            optimizer.zero_grad(set_to_none=True)
            value = loss(model, batch, recipe.paired)
            value.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            total += value.detach() * len(idx)
        schedule.step()
        row = dict(
            epoch=epoch,
            training=float(total) / train_cases.groups,
            **validation(model, dev),
        )
        if progress:
            progress(row)
        results.append(row)
        if score is None or row["objective"] < score:
            score = row["objective"]
            best = {
                k: v.detach().cpu().numpy().copy()
                for k, v in model.state_dict().items()
            }
    return best, results


def verify_selection(replayed, cases, expected):
    errors = []
    for start in range(0, len(cases.path), 192):
        idx = slice(start, start + 192)
        got = replayed.predict(cases.x.take(idx))
        errors.append(got.path - cases.path[idx])
    delta = np.concatenate(errors)
    pos = np.linalg.norm(delta[:, :, :2], axis=2)
    yaw = np.abs(np.arctan2(np.sin(delta[:, -1, 2]), np.cos(delta[:, -1, 2])))
    if (
        max(
            abs(pos[:, -1].mean() - expected["position_m"]),
            abs(yaw.mean() - expected["yaw_rad"]),
            abs(pos.mean() - expected["average_m"]),
        )
        > 5e-6
    ):
        raise ValueError("exported wheel dynamics disagree with selected network")


def train(root, out, recipe, *, device="cpu", threads=2):
    if (
        device not in ("cpu", "cuda")
        or type(threads) is not int
        or not 1 <= threads <= 32
    ):
        raise ValueError("invalid training resources")
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(device == "cpu")
    start = perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    train_cases = load(root, "fit")
    development = load(root, "dev")
    with (out / "curve.jsonl").open("xb") as f:

        def progress(row):
            f.write(canonical(row) + b"\n")
            f.flush()
            if row["epoch"] == 1 or row["epoch"] % 5 == 0:
                print(canonical(row).decode(), flush=True)

        state, results = fit(
            train_cases, development, recipe, device=device, progress=progress
        )
    curve = (out / "curve.jsonl").read_bytes()
    buf = io.BytesIO()
    np.savez(buf, **state)
    raw = buf.getvalue()
    meta = dict(
        format="wheel-terrain-1",
        scope="synthetic",
        recipe=asdict(recipe),
        data={
            d.split: dict(groups=d.groups, manifest=d.fingerprint)
            for d in (train_cases, development)
        },
        base_model=train_cases.base_model,
        selected=min(results, key=lambda d: d["objective"]),
        weights=digest(raw),
        history=digest(curve),
        versions=dict(
            numpy=np.__version__,
            torch=str(torch.__version__),
            device=device,
            threads=threads,
        ),
    )
    seal(out / "weights.npz", raw)
    seal(out / "model.json", canonical(meta) + b"\n")
    replay = Model.load(out, base_model=train_cases.base_model)
    verify_selection(replay, development, meta["selected"])
    print(
        canonical(
            dict(
                selected=meta["selected"],
                seconds=perf_counter() - start,
                identity=replay.identity,
            )
        ).decode()
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--blind", action="store_true")
    p.add_argument("--paired", type=float, default=0.5)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--channels", type=int, default=12)
    p.add_argument("--epochs", type=int, default=48)
    p.add_argument("--groups", type=int, default=96)
    p.add_argument("--step", type=float, default=0.003)
    p.add_argument("--no-mirror", action="store_true")
    p.add_argument("--seed", type=int, default=521)
    a = p.parse_args()
    recipe = Recipe(
        not a.blind,
        0 if a.blind else a.paired,
        a.width,
        a.channels,
        a.epochs,
        a.groups,
        a.step,
        not a.no_mirror,
        a.seed,
    )
    train(a.root, a.output, recipe, device=a.device, threads=a.threads)


if __name__ == "__main__":
    main()
