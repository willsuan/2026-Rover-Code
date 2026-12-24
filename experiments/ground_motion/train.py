"""Fit the ground-only and stereo-assisted temporal corrections on separate drives."""

from __future__ import annotations
import argparse
from dataclasses import dataclass, asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn
from rover_replay.records import digest, canonical, seal
from visual_motion import evidence as E, train as reference
from wheel_localization.model import numeric
from . import corpus as C, generate as G, inputs as I, model as M


@dataclass(frozen=True)
class Recipe:
    epochs: int = 48
    batch: int = 96
    seed: int = 356044
    lr: float = 0.003


class Gate(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        h = M.HIDDEN
        n = M.sources(mode)
        self.embed = nn.Linear(I.WIDTH[mode], h)
        self.local = nn.ModuleList(nn.Linear(h, 2 * h) for _ in M.DELAYS)
        self.past = nn.ModuleList(nn.Linear(h, 2 * h, bias=False) for _ in M.DELAYS)
        self.read = nn.Linear(h, 2 * n + 3)
        with torch.no_grad():
            self.read.weight.mul_(0.08)
            self.read.bias.zero_()
            self.read.bias[:-3].copy_(
                torch.tensor([-3.0, 1.0, 2.4][:n]).repeat_interleave(2)
            )

    def forward(self, b):
        x = fn.silu(self.embed(b.features))
        for lag, local, past in zip(M.DELAYS, self.local, self.past, strict=True):
            y = local(x)
            if lag < x.shape[1]:
                y = y + fn.pad(past(x[:, :-lag]), (0, 0, lag, 0))
            a, g = y.chunk(2, -1)
            x = x + 0.6 * torch.tanh(a) * torch.sigmoid(g)
        y = self.read(x)
        mask = b.valid
        logit = y[..., :-3].reshape(*mask.shape, 2)
        mass = logit.masked_fill(~mask[..., None], -torch.inf).softmax(dim=-2)
        available = mask[..., 1:].any(-1)
        v = (b.choices * mass).sum(-2) + M.LIMIT * torch.tanh(y[..., -3:-1])
        scale = torch.exp((y[..., -1] - 4).clamp(-7, 0.5))
        return (
            torch.where(available[..., None], v, b.choices[..., 0, :]),
            torch.where(available, scale, b.spread),
        )

    def export(self):
        return M.Model(
            self.mode,
            {k: x.detach().cpu().numpy().copy() for k, x in self.state_dict().items()},
        )


def pack(view, truth, device):
    data = E.Batch(
        "none", view.features, view.mask, view.choices, view.scale, view.omega
    )
    return reference.Examples.pack(data, truth, device)


@torch.no_grad()
def assess(net, dev):
    e, _, _ = dev.errors(net)
    d = e[:, -1]
    mean = float(d.mean().cpu())
    p95 = float(torch.quantile(d, 0.95).cpu())
    return dict(mean=mean, p95=p95, objective=mean + 0.25 * p95)


def learn(mode, fit, dev, cfg, *, device="cpu"):
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    train = pack(fit.view(mode), fit.truth, device)
    panel = dev.view(mode)
    val = pack(panel, dev.truth, device)
    model = Gate(mode).to(device)
    solver = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        solver, cfg.epochs, eta_min=0.04 * cfg.lr
    )
    log = []
    best = np.inf
    start = perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        ids = rng.permutation(len(train.features))
        total = 0.0
        for first in range(0, len(ids), cfg.batch):
            take = ids[first : first + cfg.batch]
            batch = train.take(torch.from_numpy(take).to(device))
            solver.zero_grad(set_to_none=True)
            loss = batch.loss(model)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            solver.step()
            total += len(take) * float(loss.detach().cpu())
        schedule.step()
        record = dict(epoch=epoch, loss=total / len(ids), **assess(model, val))
        log.append(record)
        if record["objective"] < best:
            best = record["objective"]
            chosen = model.export()
            with torch.no_grad():
                ref_v, ref_s = (x.cpu().numpy() for x in model(val))
        if epoch <= 2 or epoch % 4 == 0:
            print(
                mode,
                epoch,
                round(record["objective"], 6),
                round(perf_counter() - start, 2),
                flush=True,
            )
    pred = chosen(panel)
    delta = max(
        float(np.max(abs(ref_v - pred.velocity))),
        float(np.max(abs(ref_s - pred.scale))),
    )
    if not np.isfinite(delta) or delta > 3e-5:
        raise ValueError("different portable estimates")
    return chosen, log, delta


def fit(root, out, mode, *, pilot=False, verify=False, device="cpu"):
    a = C.load(root, G.TRAIN, pilot=pilot)
    b = C.load(root, ("dev",), pilot=pilot)
    C.separate(a, b)
    cfg = Recipe(epochs=3, batch=4) if pilot else Recipe()
    model, log, delta = learn(mode, a, b, cfg, device=device)
    buf = numeric(model.weights)
    curve = canonical(log) + b"\n"
    ids = {**a.keys, **b.keys}
    doc = dict(
        format="ground-estimate-1",
        scope="synthetic",
        mode=mode,
        pilot=pilot,
        inputs=ids,
        device=device,
        recipe=asdict(cfg),
        weights=digest(buf),
        epochs=digest(curve),
        best=min(log, key=lambda x: x["objective"]),
        error=delta,
        local=I.L.PROFILE,
        camera=I.P.PROFILE if mode == "dual" else None,
        versions=dict(torch=str(torch.__version__), numpy=np.__version__),
        code={
            **C.code(),
            "model": digest(Path(M.__file__).read_bytes()),
            "loss": digest(Path(reference.__file__).read_bytes()),
            "fit": digest(Path(__file__).read_bytes()),
        },
    )
    for name, data in [
        ("model.npz", buf),
        ("epochs.json", curve),
        ("model.json", canonical(doc) + b"\n"),
    ]:
        path = out / mode / name
        if verify:
            if path.read_bytes() != data:
                raise ValueError("changed fit")
        else:
            seal(path, data)
    return M.Model.load(out, mode, pilot=pilot, inputs=ids).key


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("modes", choices=I.MODES, nargs="+")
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
