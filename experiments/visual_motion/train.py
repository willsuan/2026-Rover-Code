"""Fit a causal mixture of per-axis translations with a separate error indicator."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn

from rover_replay.records import canonical, digest, seal
from wheel_localization import signals as S, model as W
from . import cohort as T, evidence as E, fusion as F


@dataclass(frozen=True)
class Recipe:
    epochs: int = 48
    batch: int = 128
    lr: float = 0.0025
    seed: int = 691021


@dataclass
class Examples:
    features: torch.Tensor
    valid: torch.Tensor
    choices: torch.Tensor
    velocity: torch.Tensor
    xy: torch.Tensor
    trig: torch.Tensor
    spread: torch.Tensor

    @classmethod
    def pack(cls, b, truth, device):
        angle = (b.omega.cumsum(1) - 0.5 * b.omega) * S.DT
        trig = np.stack((np.cos(angle), np.sin(angle)), axis=-1)

        def tensor(x):
            return torch.from_numpy(np.ascontiguousarray(x)).to(device)

        return cls(
            *map(
                tensor,
                (
                    b.features,
                    b.valid,
                    b.choices,
                    S.velocity(truth),
                    truth[..., :2],
                    trig,
                    b.spread,
                ),
            )
        )

    def take(self, ids):
        return Examples(*(a[ids] for a in vars(self).values()))

    def errors(self, model):
        v, scale = model(self)
        c, s = self.trig.unbind(-1)
        x, y = v.unbind(-1)
        xy = torch.stack((c * x - s * y, s * x + c * y), dim=-1).cumsum(1) * S.DT

        def metric(x):
            return (x.square().sum(-1) + 1.0e-9).sqrt()

        return metric(xy - self.xy), metric(self.velocity - v), scale

    def loss(self, model):
        path, error, scale = self.errors(model)
        auxiliary = error.detach() / scale + torch.log(scale)
        return (
            error.mean()
            + 0.9 * path.mean()
            + 0.6 * path[:, -1].mean()
            + 0.001 * auxiliary.mean()
        )


class Gate(nn.Module):
    def __init__(self, kind):
        super().__init__()
        h = F.HIDDEN
        self.kind = kind
        self.delays = F.layers(kind)
        self.embed = nn.Linear(E.WIDTH, h)
        self.base = nn.ModuleList(nn.Linear(h, h) for _ in self.delays)
        self.memory = nn.ModuleList(nn.Linear(h, h, bias=False) for _ in self.delays)
        self.read = nn.Linear(h, F.OUTPUTS)
        with torch.no_grad():
            self.read.weight.mul_(0.1)
            self.read.bias.zero_()
            self.read.bias[:-3].copy_(torch.tensor(F.START).repeat_interleave(2))

    def forward(self, data):
        a = fn.silu(self.embed(data.features))
        for lag, layer, memory in zip(self.delays, self.base, self.memory, strict=True):
            b = layer(a)
            if lag < a.shape[1]:
                b = b + fn.pad(memory(a[:, :-lag]), (0, 0, lag, 0))
            a = a + 0.65 * fn.silu(b)
        y = self.read(a)
        mask = data.valid
        raw = y[..., :-3].reshape(*mask.shape, 2)
        mass = raw.masked_fill(~mask[..., None], -torch.inf).softmax(dim=-2)
        v = (mass * data.choices).sum(dim=-2)
        active = mask[..., 1:].any(dim=-1)
        if self.kind == "corrected":
            v = v + F.MAX_CORRECTION * torch.tanh(y[..., -3:-1]) * active[..., None]
        z = torch.exp((y[..., -1] - 4).clamp(-7.0, 0.5))
        return v, torch.where(active, z, data.spread)

    def export(self):
        return {
            k: v.detach().cpu().numpy().copy() for k, v in self.state_dict().items()
        }


def prepare(panel, local):
    return {m: E.encode(panel.view(m), local) for m in E.MODES}


@torch.no_grad()
def metrics(model, batches):
    values = {}
    for m, ex in batches.items():
        paths, v, _ = ex.errors(model)
        scores = torch.stack((paths[:, -1].mean(), paths.mean(), v.mean()))
        values[m] = scores.cpu().tolist()
    result = float(np.mean([v[:2] for v in values.values()]))
    if not np.isfinite(result):
        raise ValueError("nonfinite validation")
    return result, values


@torch.no_grad()
def compare(weights, kind, dev, truth):
    gate = Gate(kind)
    gate.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
    reader = F.Model(kind, weights)
    worst = 0.0
    for b in dev.values():
        portable = reader(b)
        torch_v, torch_scale = gate(Examples.pack(b, truth, "cpu"))
        for a, x in ((portable.velocity, torch_v), (portable.scale, torch_scale)):
            worst = max(worst, float(abs(a - x.numpy()).max()))
            np.testing.assert_allclose(a, x.numpy(), atol=2.0e-5, rtol=3.0e-5)
    return worst


def fit(kind, recipe, train, dev, local, *, device="cpu", report=None):
    a = prepare(train, local)
    if kind == "constant":
        return {m: F.constant_fit(x, train.truth) for m, x in a.items()}, [], None
    b = prepare(dev, local)
    data = {m: Examples.pack(v, train.truth, device) for m, v in a.items()}
    holdout = {m: Examples.pack(v, dev.truth, device) for m, v in b.items()}
    torch.manual_seed(recipe.seed)
    rng = np.random.default_rng(recipe.seed)
    model = Gate(kind).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=recipe.lr, weight_decay=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, T_max=recipe.epochs, eta_min=recipe.lr * 0.06
    )
    log = []
    best = float("inf")
    for epoch in range(1, recipe.epochs + 1):
        order = rng.permutation(len(train.rows))
        total = torch.zeros((), device=device)
        for step, start in enumerate(range(0, len(order), recipe.batch)):
            ids = order[start : start + recipe.batch]
            # Alternate encoder layouts. Each drive appears once per epoch.
            group = E.MODES[(epoch + step) % len(E.MODES)]
            item = data[group].take(ids)
            optim.zero_grad(set_to_none=True)
            loss = item.loss(model)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 0.30, error_if_nonfinite=True
            )
            optim.step()
            total = total + loss.detach() * len(ids)
        schedule.step()
        objective, values = metrics(model, holdout)
        entry = dict(
            epoch=epoch,
            objective=objective,
            loss=float(total.item() / len(order)),
            scores=values,
        )
        log.append(entry)
        if objective < best:
            best = objective
            weights = model.export()
        if report:
            report(entry)
    return weights, log, compare(weights, kind, b, dev.truth)


def train(root, prior, output, kind, *, device="cpu", pilot=False, verify=False):
    recipe = Recipe(epochs=3, batch=4) if pilot else Recipe()
    local = W.Model.load(prior, "mixed")
    data, dev, ids = T.training(root, pilot=pilot)
    start = perf_counter()

    def progress(row):
        print(
            kind,
            row["epoch"],
            round(row["loss"], 6),
            round(row["objective"], 6),
            round(perf_counter() - start, 2),
            flush=True,
        )

    weights, history, check = fit(
        kind, recipe, data, dev, local, device=device, report=progress
    )
    epochs = canonical(history) + b"\n"
    raw = W.numeric(weights)
    source = T.code()
    source["train"] = digest(Path(__file__).read_bytes())
    record = dict(
        format="stereo-gate-1",
        scope="simulation",
        pilot=pilot,
        local=local.key,
        kind=kind,
        code=source,
        recipe=asdict(recipe),
        device=device,
        torch=str(torch.__version__),
        numpy=np.__version__,
        sources=ids,
        curve=digest(epochs),
        sha=digest(raw),
        agreement=check,
        selected=min(history, key=lambda v: v["objective"])["epoch"]
        if history
        else None,
    )
    for name, content in (
        ("weights.npz", raw),
        ("epochs.json", epochs),
        ("fit.json", canonical(record) + b"\n"),
    ):
        path = output / kind / name
        if verify:
            if path.read_bytes() != content:
                raise ValueError("training replay mismatch " + name)
        else:
            seal(path, content)
    return F.Model.load(output, kind, local.key, pilot=pilot, sources=ids).key


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "prior", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("methods", choices=F.TRAINED, nargs="+")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(a.device == "cpu")
    for name in a.methods:
        print(
            name,
            train(
                a.archive,
                a.prior,
                a.output,
                name,
                device=a.device,
                pilot=a.pilot,
                verify=a.verify,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
