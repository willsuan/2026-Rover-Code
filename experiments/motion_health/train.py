"""Fit and export conventional checks and one synthetic sensor classifier."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import io
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from rover_replay.records import canonical, digest, seal
from .signals import Past, PRIMARY, Perturbations, load, observe, epoch
from .evidence import fit_filter, channels, statistics, Checks
from .network import Recipe, Monitor, validate, vectorize, train_epoch, target
from .predict import Panel, Detector, VARIANTS


def statistics_panel(past):
    if past.partition != "fit":
        raise ValueError("expected fitting histories")
    n = len(past.actions)
    synthetic = Perturbations.draw(n, 173)
    kernel = fit_filter(observe(past, synthetic, "healthy"))
    rows = []
    for kind in PRIMARY:
        x = channels(observe(past, synthetic, kind), kernel)
        rows.append(statistics(x))
    y = np.arange(len(PRIMARY)).repeat(n)
    return kernel, Checks.fit(np.vstack(rows), y)


def fit(train: Past, dev: Past, recipe: Recipe, *, device="cpu", progress=None):
    if (
        train.partition != "fit"
        or dev.partition != "dev"
        or train.seed != dev.seed
        or train.fingerprint == dev.fingerprint
        or len(dev.actions) < 100
    ):
        raise ValueError("distinct fitting and development inputs required")
    torch.manual_seed(recipe.seed)
    kernel, baseline = statistics_panel(train)
    development = Perturbations.draw(len(dev.actions), 197)
    dx = torch.cat(
        [vectorize(observe(dev, development, k), kernel, device) for k in PRIMARY]
    )
    model = Monitor(recipe).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe.lr, weight_decay=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=recipe.epochs, eta_min=0.06 * recipe.lr
    )
    rows = []
    best = record = None
    for cycle in range(recipe.epochs):
        y, seed = epoch(len(train.actions), cycle, recipe.seed)
        h = observe(train, Perturbations.draw(len(y), seed), y)
        signals = vectorize(h, kernel, device)
        training = train_epoch(
            model, optimizer, signals, torch.from_numpy(y).to(device), recipe
        )
        schedule.step()
        report = dict(epoch=cycle + 1, training=training, **validate(model, dx))
        report["objective"] = target(report)
        rows.append(report)
        if progress:
            progress(report)
        if record is None or report["objective"] > record:
            record = report["objective"]
            best = {
                k: v.detach().cpu().numpy().copy()
                for k, v in model.state_dict().items()
            }
    model.load_state_dict({k: torch.from_numpy(v) for k, v in best.items()})
    net = Detector(recipe.kind, recipe.width, best)
    with torch.no_grad():
        for x in dx.split(512):
            cpu = net.logits(x.cpu().numpy())
            reference = model(x).cpu().numpy()
            if not np.allclose(cpu, reference, atol=5e-5, rtol=1e-5):
                raise ValueError("exported classifier disagrees with training runtime")
    return Panel(kernel, baseline, net, "unwritten"), rows


def train(root, out, recipe, *, device="cpu", threads=2):
    if (
        device not in ("cpu", "cuda")
        or type(threads) is not int
        or not 1 <= threads <= 32
    ):
        raise ValueError("training resources")
    start = perf_counter()
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(device == "cpu")
    folder = Path(out)
    folder.mkdir(exist_ok=False, parents=True)
    tr, dev = [load(root, k) for k in ("fit", "dev")]
    with (folder / "curve.jsonl").open("xb") as f:

        def update(row):
            raw = canonical(row)
            if row["epoch"] == 1 or row["epoch"] % 5 == 0:
                print(raw.decode(), flush=True)
            f.write(raw + b"\n")
            f.flush()

        panel, rows = fit(tr, dev, recipe, device=device, progress=update)
    state = io.BytesIO()
    np.savez(state, filter=panel.filter, **vars(panel.checks), **panel.net.state)
    blob = state.getvalue()
    best = max(rows, key=target)
    meta = dict(
        format="mobility-diagnostics-1",
        scope="synthetic",
        classes=list(PRIMARY),
        data={
            p.partition: dict(
                manifest=p.fingerprint, seed=p.seed, drives=len(p.actions)
            )
            for p in (tr, dev)
        },
        recipe=asdict(recipe),
        selected=best,
        versions=dict(
            torch=str(torch.__version__),
            numpy=np.__version__,
            device=device,
            threads=threads,
        ),
        curve=digest((folder / "curve.jsonl").read_bytes()),
        parameters=digest(blob),
    )
    seal(folder / "parameters.npz", blob)
    seal(folder / "model.json", canonical(meta) + b"\n")
    restored = Panel.load(folder)
    example = observe(dev, Perturbations.draw(len(dev.actions), 197), "healthy").take(
        slice(0, 32)
    )
    replay = restored.scores(example)
    if any(not np.array_equal(v, replay[k]) for k, v in panel.scores(example).items()):
        raise ValueError("reload discrepancy")
    print(
        canonical(
            dict(
                seconds=perf_counter() - start,
                selected=best,
                identity=restored.identity,
            )
        ).decode()
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("training_drives", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--kind", choices=VARIANTS, default="temporal")
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--hard", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=229)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a = p.parse_args()
    recipe = Recipe(a.kind, a.width, a.epochs, a.batch, a.lr, a.seed, a.hard)
    train(a.training_drives, a.output, recipe, device=a.device, threads=a.threads)


if __name__ == "__main__":
    main()
