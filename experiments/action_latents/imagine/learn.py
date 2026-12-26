"""Fit the conditional mean, two Gaussian controls and a residual flow on CPU."""

from __future__ import annotations

import argparse
from pathlib import Path
import time
import io

import numpy as np
import torch
from torch import nn
from rover_replay.records import canonical, digest, parse
from . import views, field
from .. import corpus

SEED = 365009
EPOCHS = 24
BATCH = 32


def setup():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)


def code():
    base = Path(__file__).parent
    return {
        p: digest((base / p).read_bytes())
        for p in (
            "field.py",
            "projection.py",
            "views.py",
            "learn.py",
            "../render.py",
            "../observe.py",
            "../cache.py",
            "../corpus.py",
            "../../terrain_forecast/sensor.py",
            "../../../ros2_ws/src/rover_replay/rover_replay/ground.py",
        )
    }


class System(nn.Module):
    def __init__(self):
        super().__init__()
        self.mean = field.Mean()
        self.flow = field.Flow()
        self.raw = field.Transform()
        self.after = field.Transform()

    def encode(self):
        return corpus.encode(
            {k: t.detach().cpu().numpy() for k, t in self.state_dict().items()}
        )

    @classmethod
    def decode(cls, blob):
        model = cls()
        reference = model.state_dict()
        with np.load(io.BytesIO(blob), allow_pickle=False) as data:
            if sorted(data.files) != sorted(reference):
                raise ValueError("incomplete generator weights")
            batch = {}
            for key, spec in reference.items():
                x = data[key]
                if (
                    x.dtype != np.float32
                    or x.shape != spec.shape
                    or not np.isfinite(x).all()
                ):
                    raise ValueError("malformed generator tensor")
                batch[key] = torch.from_numpy(x)
        model.load_state_dict(batch, strict=True)
        model.eval()
        return model


def schedule(n):
    for i in range(0, n, BATCH):
        yield slice(i, i + BATCH)


@torch.no_grad()
def develop(model, data):
    loss = 0.0
    for ix in schedule(len(data)):
        d, y = data.batch(ix)
        predicted = field.add(d, model.mean(d))
        loss += float((predicted - y).square().mean((2, 3, 4, 5)).sqrt().double().sum())
    return loss / (len(data) * 7)


@torch.no_grad()
def condition(model, training):
    # The same data and scale are used for the two Gaussian comparators.
    def residuals(center):
        for ix in schedule(len(training)):
            d, y = training.batch(ix)
            target = field.subtract(d, y)
            yield target - model.mean(d) if center else target

    model.raw.estimate(residuals(False))
    model.after.estimate(residuals(True))


def train(model, train_set, validation, component, epochs, report=None):
    if (train_set.part, validation.part) != ("fit", "dev") or {
        train_set.fault,
        validation.fault,
    } != {"clean"}:
        raise ValueError("fit and clean development only")
    if (
        type(epochs) is not int
        or not 1 <= epochs <= 96
        or component not in ("mean", "flow")
    ):
        raise ValueError("training recipe")
    branch = getattr(model, component)
    optimizer = torch.optim.AdamW(
        branch.parameters(), lr=0.003, weight_decay=0.004, foreach=False
    )
    steps = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.0002
    )
    curve = []
    best = 1.0e9
    state = None
    for epoch in range(epochs):
        total = 0.0
        order = torch.randperm(len(train_set))
        model.eval()
        branch.train()
        for ix in schedule(len(train_set)):
            d, y = train_set.batch(order[ix])
            optimizer.zero_grad(set_to_none=True)
            observed = field.subtract(d, y)
            if component == "mean":
                loss = (model.mean(d) - observed).square().mean()
            else:
                with torch.no_grad():
                    residual = model.after.pack(observed - model.mean(d))
                loss = branch.loss(d, residual)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(branch.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * len(y)
        steps.step()
        model.eval()
        record = dict(epoch=epoch + 1, train=total / len(train_set))
        if component == "mean":
            score = develop(model, validation)
            record["development"] = score
            if score < best:
                best = score
                state = {k: t.clone() for k, t in branch.state_dict().items()}
        curve.append(record)
        if report is not None:
            report(component, record)
    # Use the last step for flow. It never sees the development targets.
    if state is not None:
        branch.load_state_dict(state)
    return curve


def build(root, dest, epochs, verify=False, report=None):
    setup()
    start = time.perf_counter()
    data = views.load(root, "fit", controls=False)
    validation = views.load(root, "dev", controls=False)
    seconds = dict(prepare=time.perf_counter() - start)
    model = System()
    curve = {}
    for role in ("mean", "flow"):
        start = time.perf_counter()
        if role == "flow":
            condition(model, data)
        curve[role] = train(model, data, validation, role, epochs, report)
        seconds[role] = time.perf_counter() - start
    raw = model.encode()
    manifest = dict(
        format="conditional-view-generator-1",
        seed=SEED,
        batch=BATCH,
        epochs=epochs,
        history=curve,
        fit=data.hashes,
        development=validation.hashes,
        counts=[len(data), len(validation)],
        code=code(),
        versions=dict(numpy=np.__version__, torch=str(torch.__version__)),
        parameters={
            k: sum(p.numel() for p in m.parameters()) for k, m in model.named_children()
        },
        weights=digest(raw),
    )
    info = canonical(manifest)
    dest.mkdir(exist_ok=True, parents=True)
    corpus.write_once(dest / "field.npz", raw, verify)
    corpus.write_once(dest / "fit.json", info, verify)
    return digest(info), seconds


def read(dest, expected, *, full=True):
    data = (dest / "fit.json").read_bytes()
    info = parse(data)
    if (
        digest(data) != expected
        or canonical(info) != data
        or info["format"] != "conditional-view-generator-1"
        or info["code"] != code()
        or info["seed"] != SEED
        or info["batch"] != BATCH
        or full
        and (info["counts"] != [6144, 1024] or info["epochs"] != EPOCHS)
    ):
        raise ValueError("changed generator or training recipe")
    weights = (dest / "field.npz").read_bytes()
    if digest(weights) != info["weights"]:
        raise ValueError("changed generator parameters")
    return System.decode(weights), info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--timing", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    ref = time.perf_counter()

    def log(key, row):
        print(key, row, round(time.perf_counter() - ref, 2), flush=True)

    sig, seconds = build(args.root, args.dest, args.epochs, args.verify, log)
    if args.timing:
        corpus.write_once(
            args.timing, canonical(dict(sha256=sig, seconds=seconds)), False
        )
    print(sig, seconds)


if __name__ == "__main__":
    main()
