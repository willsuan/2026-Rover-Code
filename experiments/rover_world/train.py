"""Fit only the chronological training prefix. Choose epochs on development runs."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import io
from pathlib import Path
import time

import numpy as np
import torch

from rover_replay.records import canonical, digest, seal

from .context import Context
from .dataset import load, split, SOURCES
from .learning import Dynamics, examples, objective
from .distill import student_examples
from .forecast import Ensemble
from .predict import Model


@dataclass(frozen=True)
class Recipe:
    seed: int = 137
    width: int = 48
    epochs: int = 90
    batch_size: int = 192
    learning_rate: float = 0.003
    path_weight: float = 0.18
    wheel_weight: float = 0.35
    mirror: bool = True
    imitate: float = 0.0
    novel: float = 0.0

    def __post_init__(self):
        if not (
            0 <= self.seed < 2**32
            and 4 <= self.width <= 256
            and 1 <= self.epochs <= 3000
            and 8 <= self.batch_size <= 8192
            and 0 < self.learning_rate <= 0.2
            and 0 <= self.path_weight <= 10
            and 0 <= self.wheel_weight <= 10
            and 0 <= self.imitate < 1
            and 0 <= self.novel <= 1
        ):
            raise ValueError("training recipe")


def prepare(folder, names):
    data = {name: split(load(folder, name)) for name in names}
    training = {k: v["fit"] for k, v in data.items()}
    development = {k: v["dev"] for k, v in data.items()}
    contexts = {k: Context.fit(d) for k, d in training.items()}
    return contexts, training, development


def describe(context):
    cfg = asdict(context)
    for key in ("nominal", "bounded"):
        cfg[key]["coefficients"] = cfg[key]["coefficients"].tolist()
    return cfg


def learn(recipe: Recipe, context, fit, dev, *, device, report=None, teacher=None):
    torch.manual_seed(recipe.seed)
    if (teacher is not None) != bool(recipe.imitate or recipe.novel):
        raise ValueError("provide teachers only with a nonzero distillation weight")
    train = (
        student_examples(recipe, context, fit, teacher, device=device)
        if teacher is not None
        else examples(context, fit, mirror=recipe.mirror, device=device)
    )
    valid = examples(context, dev, mirror=False, device=device)
    net = Dynamics(train.features.shape[-1], recipe.width).to(device)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=recipe.learning_rate, weight_decay=0.003
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, recipe.epochs, eta_min=0.00005
    )
    history = []
    best = None
    score = float("inf")
    n = len(train.features)
    for epoch in range(recipe.epochs):
        net.train()
        total = torch.zeros((), device=device)
        for index in torch.randperm(n, device=device).split(recipe.batch_size):
            optimizer.zero_grad(set_to_none=True)
            batch = train.take(index)
            loss = objective(
                net,
                batch,
                path_weight=recipe.path_weight,
                wheel_weight=recipe.wheel_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            total += loss.detach() * len(index)
        scheduler.step()
        net.eval()
        with torch.inference_mode():
            valid_score = objective(net, valid, path_weight=0, wheel_weight=0).item()
            values = dict(
                epoch=epoch + 1, training=(total / n).item(), development=valid_score
            )
            if not np.isfinite([values["training"], valid_score]).all():
                raise ValueError("nonfinite learning curve")
            history.append(values)
            if valid_score < score:
                best = {
                    k: v.detach().cpu().numpy().copy()
                    for k, v in net.state_dict().items()
                }
                score = valid_score
            if report:
                report(values)
    return best, history


def train(folder, out, *, names, device, recipe, teacher=None):
    out.mkdir(exist_ok=False, parents=True)
    start = time.perf_counter()
    context, fit, dev = prepare(folder, names)
    with (out / "learning.jsonl").open("xb") as progress:

        def report(row):
            progress.write(canonical(row) + b"\n")
            progress.flush()
            if row["epoch"] % 10 == 0 or row["epoch"] == 1:
                print(canonical(row).decode(), flush=True)

        state, curve = learn(
            recipe, context, fit, dev, device=device, report=report, teacher=teacher
        )

    buf = io.BytesIO()
    np.savez(buf, **state)
    seal(out / "weights.npz", buf.getvalue())
    meta = dict(
        format="rover-motion-gru-1",
        scope="offline",
        recipe=asdict(recipe),
        teachers=[m.identity for m in teacher.models] if teacher is not None else [],
        versions=dict(
            numpy=np.__version__, torch=str(torch.__version__), device=device
        ),
        sha256=digest(buf.getvalue()),
        sources={n: SOURCES[n][1] for n in names},
        fit={k: len(d.row) for k, d in fit.items()},
        dev={k: len(d.row) for k, d in dev.items()},
        context={k: describe(c) for k, c in context.items()},
        curve_sha256=digest((out / "learning.jsonl").read_bytes()),
        selected=min(curve, key=lambda v: v["development"]),
    )
    seal(out / "model.json", canonical(meta) + b"\n")
    print(
        canonical(
            dict(
                weights=meta["sha256"],
                selected=meta["selected"],
                seconds=time.perf_counter() - start,
            )
        ).decode()
    )
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--seed", type=int, default=137)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--epochs", type=int, default=90)
    p.add_argument("--batch-size", type=int, default=192)
    p.add_argument("--learning-rate", type=float, default=0.003)
    p.add_argument("--path-weight", type=float, default=0.18)
    p.add_argument("--wheel-weight", type=float, default=0.35)
    p.add_argument("--no-mirror", action="store_true")
    p.add_argument("--teachers", type=Path, nargs="+")
    p.add_argument("--imitate", type=float, default=0.0)
    p.add_argument("--novel", type=float, default=0.0)
    p.add_argument("--exclude", choices=list(SOURCES), nargs="+", default=[])
    a = p.parse_args()
    names = [k for k in SOURCES if k not in a.exclude]
    if not names or not 1 <= a.threads <= 64:
        p.error("at least one recording and 1 to 64 threads")
    recipe = Recipe(
        seed=a.seed,
        width=a.width,
        epochs=a.epochs,
        batch_size=a.batch_size,
        learning_rate=a.learning_rate,
        path_weight=a.path_weight,
        wheel_weight=a.wheel_weight,
        mirror=not a.no_mirror,
        imitate=a.imitate,
        novel=a.novel,
    )
    torch.set_num_threads(a.threads)
    if a.device == "cpu":
        torch.use_deterministic_algorithms(True)
    teacher = (
        Ensemble([Model.load(folder) for folder in a.teachers]) if a.teachers else None
    )
    train(
        a.folder, a.output, names=names, device=a.device, recipe=recipe, teacher=teacher
    )


if __name__ == "__main__":
    main()
