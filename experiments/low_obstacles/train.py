"""Fit a small two-view network to rasterized obstacle coverage."""

from __future__ import annotations
from dataclasses import asdict, dataclass
from pathlib import Path
import argparse
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rover_replay.records import digest, canonical, seal
from wheel_localization.model import numeric
from . import data as D, model as M


@dataclass(frozen=True)
class Recipe:
    seed: int = 829341
    epochs: int = 28
    batch: int = 48
    lr: float = 0.003


class Net(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.register_buffer(
            "coordinate",
            torch.from_numpy(M.context(mode))[None, None],
            persistent=False,
        )
        for k, (out, inp, size) in M.LAYERS.items():
            setattr(self, k, nn.Conv2d(inp, out, size, padding=size // 2))
        with torch.no_grad():
            self.project.bias.fill_(-3.0)

    def forward(self, x):
        a, b = (
            F.relu(self.encode(x.flatten(0, 1)))
            .reshape(len(x), 2, M.EMBED, *x.shape[-2:])
            .unbind(1)
        )
        both = torch.cat(
            [
                0.5 * (a + b),
                torch.abs(a - b),
                self.coordinate.expand(len(x), -1, -1, -1),
            ],
            dim=1,
        )
        z = F.relu(self.combine(both))
        return self.project(z + F.relu(self.spatial(z))).squeeze(1)

    def export(self):
        return M.Model(
            {k: t.detach().cpu().numpy().copy() for k, t in self.state_dict().items()},
            self.mode,
        )


def loss(logits, target):
    # One percent occupancy is common. Weight positives but preserve explicit
    # negative windows, including fully visible empty tables.
    local = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    bce = (local * (1.0 + 5.0 * target)).mean()
    pred = logits.sigmoid()
    overlap = (pred * target).sum((-2, -1))
    mass = pred.sum((-2, -1)) + target.sum((-2, -1))
    dice = 1.0 - (2 * overlap + 1.0) / (mass + 1.0)
    return bce + 0.18 * dice.mean()


def prepare(raw, examples, device):
    return (
        torch.from_numpy(M.prepare(raw)).to(device),
        torch.from_numpy(examples).to(device),
    )


@torch.no_grad()
def evaluate(net, validation):
    x, y = validation
    pred = torch.cat([net(t) for t in x.split(32)])
    target = y >= 0.5
    positive = pred > 0
    intersection = (target & positive).sum().item()
    true_pixels = max(1, target.sum().item())
    proposed = max(1, positive.sum().item())
    return dict(
        loss=loss(pred, y).item(),
        recall=intersection / true_pixels,
        precision=intersection / proposed,
        pixel_iou=intersection / max(1, (target | positive).sum().item()),
    ), pred.cpu().numpy()


def learn(training, dev, cfg, mode, *, device="cpu"):
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    network = Net(mode).to(device)
    solver = torch.optim.AdamW(network.parameters(), lr=cfg.lr, weight_decay=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        solver, cfg.epochs, eta_min=0.05 * cfg.lr
    )
    x, y = prepare(*training.learning(), device)
    raw, coverage = dev.learning()
    validation = prepare(raw, coverage, device)
    best = np.inf
    start = perf_counter()
    logs = []
    for epoch in range(1, cfg.epochs + 1):
        order = rng.permutation(len(x))
        total = 0.0
        for i in range(0, len(x), cfg.batch):
            target = torch.from_numpy(order[i : i + cfg.batch]).to(device)
            a, b = x[target], y[target]
            flips = [k for k in (-1, -2) if rng.random() < 0.5]
            if flips:
                a, b = a.flip(flips), b.flip(flips)
            solver.zero_grad(set_to_none=True)
            err = loss(network(a), b)
            err.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 2.0, error_if_nonfinite=True)
            solver.step()
            total += len(a) * err.item()
        schedule.step()
        row, test = evaluate(network, validation)
        logs.append(dict(epoch=epoch, training_loss=total / len(x), **row))
        if row["loss"] < best:
            best = row["loss"]
            model = network.export()
            reference = test.copy()
        print(
            epoch,
            round(row["loss"], 5),
            round(row["pixel_iou"], 4),
            round(perf_counter() - start, 2),
            flush=True,
        )
    portable = model(raw)
    delta = float(np.max(np.abs(portable - reference)))
    discrepancy = int(np.count_nonzero((portable > 0) != (reference > 0)))
    if not np.allclose(portable, reference, atol=8e-5, rtol=3e-5):
        raise ValueError("different portable occupancy estimates")
    return model, logs, dict(max_error=delta, changed=discrepancy, cells=portable.size)


def fit(root, out, mode, *, pilot=False, verify=False, device="cpu"):
    training = D.load(root, D.A.FIT, pilot=pilot)
    dev = D.load(root, ("dev",), pilot=pilot)
    D.separate(training, dev)
    cfg = Recipe(epochs=15, batch=12) if pilot else Recipe()
    net, logs, match = learn(training, dev, cfg, mode, device=device)
    weights = numeric(net.weights)
    history = canonical(logs) + b"\n"
    inputs = {**training.keys, **dev.keys}

    def dimensions(d):
        return dict(total=len(d.scenes), usable=int(d.arrays["valid"].sum()))

    doc = dict(
        format="low-obstacles-1",
        scope="synthetic",
        pilot=pilot,
        device=device,
        mode=mode,
        recipe=asdict(cfg),
        inputs=inputs,
        training=dimensions(training),
        development=dimensions(dev),
        versions=dict(torch=str(torch.__version__), numpy=np.__version__),
        best=min(logs, key=lambda r: r["loss"]),
        comparison=match,
        code={
            **D.code(),
            "trainer": digest(Path(__file__).read_bytes()),
            "network": digest(Path(M.__file__).read_bytes()),
        },
        weights=digest(weights),
        history=digest(history),
    )
    for k, raw in (
        ("weights.npz", weights),
        ("epochs.json", history),
        ("model.json", canonical(doc) + b"\n"),
    ):
        path = out / mode / k
        if verify:
            if path.read_bytes() != raw:
                raise ValueError("changed training output")
        else:
            seal(path, raw)
    return M.Model.load(out, mode, pilot=pilot, keys=inputs).key


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("modes", choices=M.MODES, nargs="+")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(a.device == "cpu")
    for mode in a.modes:
        print(
            mode,
            fit(a.root, a.out, mode, pilot=a.pilot, verify=a.verify, device=a.device),
            flush=True,
        )


if __name__ == "__main__":
    main()
