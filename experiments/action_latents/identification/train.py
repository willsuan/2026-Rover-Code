"""Fit one causal correction for all matched calibration-memory alternatives."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rover_replay.records import canonical, digest
from .. import corpus
from ..missing_rates import replay
from . import design, memory, dataset, predict


class Update(nn.Module):
    def __init__(self):
        super().__init__()
        h = predict.HIDDEN
        self.encode = nn.Linear(memory.CHANNELS, h)
        self.context = nn.Linear(2 * h, h)
        self.update = nn.Linear(h, 5)
        for k, a in (
            ("reflect", memory.SIGN),
            ("sign", predict.OUTPUT),
            ("scale", predict.RELATIVE),
        ):
            self.register_buffer(k, torch.tensor(a.tolist()), persistent=False)

    def forward(self, features):
        x = torch.stack([features, features * self.reflect], dim=-3)
        z = F.silu(self.encode(x))
        prefix = z.cumsum(dim=-2) / z.new_tensor([[1.0], [2.0], [3.0], [4.0]])
        h = F.silu(self.context(torch.cat([z, prefix], dim=-1)))
        q = self.update(h)
        step = 0.5 * (q[..., 0, :, :] + self.sign * q[..., 1, :, :]) * self.scale
        return torch.cat([step[..., :4].cumsum(-2), step[..., 4:]], dim=-1)


def targets(data):
    state = torch.from_numpy(data.base)
    delta = torch.from_numpy(data.actual) - state
    return torch.from_numpy(data.fields), delta[:, None]


def criterion(residual):
    scaled = residual / residual.new_tensor([0.04, 0.04, 0.10, 0.08, 0.05])
    losses = F.smooth_l1_loss(
        scaled, torch.zeros_like(scaled), reduction="none", beta=0.25
    )
    return 0.5 * (losses.mean() + losses[..., -1, :].mean())


@torch.no_grad()
def quality(net, panel):
    net.eval()
    x, y = panel
    metrics = []
    for j in range(0, len(x), predict.BATCH):
        s = slice(j, j + predict.BATCH)
        r = net(x[s]) - y[s]
        d = r[..., :2].norm(dim=-1)
        metrics.append(
            (d[..., -1] + 0.4 * r[..., -1, 2].abs() + 0.2 * d.mean(dim=-1)).double()
        )
    return float(torch.cat(metrics).mean())


def one(train, dev, seed, epochs):
    torch.manual_seed(seed)
    model = Update()
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.003, weight_decay=0.001, foreach=False
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0002)
    rng = torch.Generator().manual_seed(seed + 1)
    curve = []
    best = blob = None
    x, y = train
    for j in range(epochs):
        model.train()
        for idx in torch.randperm(len(x), generator=rng).split(predict.BATCH):
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x[idx]) - y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 3.0, error_if_nonfinite=True
            )
            opt.step()
        schedule.step()
        score = quality(model, dev)
        if not np.isfinite(score):
            raise ValueError("invalid objective")
        curve.append(score)
        if best is None or score < curve[best]:
            best = j
            blob = corpus.encode({k: v.numpy() for k, v in model.state_dict().items()})
            predict.read_arrays(blob)
    return dict(epoch=best + 1, curve=curve, weights=digest(blob)), blob


def build(root, prior, reference, models, pads, stamps, out, *, verify, pilot):
    start = perf_counter()
    reader = replay.System.load(
        prior, design.FIT, models, reference=reference, accelerated=True
    )
    data = {}
    sources = {}
    counts = {}
    if set(stamps) != {"fit", "dev"} or len(set(stamps.values())) != 2:
        raise ValueError("distinct histories required")
    for part in ("fit", "dev"):
        stage = dataset.join(root, pads, reader, part, stamps[part], pilot=pilot)
        data[part] = targets(stage)
        sources[part] = stage.source
        counts[part] = len(stage)
        print("prepared", part, len(stage), flush=True)
    timings = dict(prepare=perf_counter() - start, runs={})
    epochs = 2 if pilot else predict.EPOCHS
    reports = {}
    for seed in predict.SEEDS:
        start = perf_counter()
        info, blob = one(data["fit"], data["dev"], seed, epochs)
        timings["runs"][str(seed)] = perf_counter() - start
        reports[str(seed)] = info
        corpus.write_once(out / f"model-{seed}.npz", blob, verify)
        print(seed, info["epoch"], min(info["curve"]), flush=True)
    info = canonical(
        dict(
            version="calibration-reader-1",
            sources=sources,
            pads=stamps,
            counts=counts,
            pilot=pilot,
            prior=design.FIT,
            epochs=epochs,
            batch=predict.BATCH,
            seeds=list(predict.SEEDS),
            models=reports,
            files=predict.code(),
            torch=str(torch.__version__),
        )
    )
    corpus.write_once(out / "fit.json", info, verify)
    predict.read(out, digest(info), pilot=pilot)
    print(digest(info), flush=True)
    return timings


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "reference", "models", "pads", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--fit", required=True)
    p.add_argument("--dev", required=True)
    p.add_argument("--timing", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cost = build(
        a.root,
        a.prior,
        a.reference,
        a.models,
        a.pads,
        dict(fit=a.fit, dev=a.dev),
        a.out,
        verify=a.verify,
        pilot=a.pilot,
    )
    if a.timing:
        corpus.write_once(a.timing, canonical(cost), False)


if __name__ == "__main__":
    main()
