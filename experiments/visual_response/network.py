"""Train a response function with shared weights across left/right reflection."""

from __future__ import annotations
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn

from rover_dynamics import motion, network as base

from . import features as F


@dataclass(frozen=True)
class Recipe:
    batch: int = 192
    epochs: int = 56
    lr: float = 0.0025
    seed: int = 119427


@dataclass(frozen=True)
class Batch:
    history: torch.Tensor
    stats: torch.Tensor
    candidate: torch.Tensor
    anchor: torch.Tensor
    activity: torch.Tensor
    twist: torch.Tensor
    path: torch.Tensor

    def take(self, idx):
        return Batch(*(x[idx] for x in vars(self).values()))

    @classmethod
    def build(cls, examples, device):
        h = examples.history()
        labels = motion.body_increments(examples.path)

        def dual(x, mirror):
            return np.stack((x, mirror(x)), axis=1)

        def process(first):
            use = slice(first, first + 128)
            context = F.condition(h.take(use))
            plan = context.offer(examples.plan[use])
            return (
                dual(context.history, F.mirror_history),
                dual(context.stats, F.reflect_stats),
                dual(plan.basis, F.mirror_plan),
                plan.base,
                plan.activity,
            )

        parts = [process(i) for i in range(0, len(h.actions), 128)]

        def tensor(a):
            return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(
                device
            )

        return cls(
            *(tensor(np.concatenate(x)) for x in zip(*parts, strict=True)),
            tensor(labels),
            tensor(examples.path),
        )

    def errors(self, model):
        vel = model(self)
        path = base.integrate(vel)
        delta = path - self.path
        track = torch.linalg.vector_norm(delta[..., :2], dim=-1) + 0.4 * abs(
            delta[..., 2]
        )
        d = vel - self.twist
        local = torch.linalg.vector_norm(d[..., :2], dim=-1) + 0.4 * abs(d[..., 2])
        return vel, track, local

    def objective(self, model):
        _, dist, local = self.errors(model)
        return (
            0.5 * dist[:, 19].mean()
            + 0.3 * dist[:, -1].mean()
            + 0.55 * dist.mean()
            + 0.42 * local.mean()
        )


class Predictor(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in F.KINDS:
            raise ValueError("predictor architecture")
        self.kind = kind
        w = F.WIDTH
        self.encode = nn.GRU(F.HISTORY, w, batch_first=True)
        self.seed = nn.Linear(w + F.STATS, w)
        if kind == "recurrent":
            self.step = nn.GRU(w + F.BASIS, w, batch_first=True)
            self.project = nn.Linear(w + F.BASIS, w)
            self.output = nn.Linear(w, 3)
        else:
            self.filters = nn.Linear(w, 3 * F.BASIS)
            with torch.no_grad():
                self.filters.weight.mul_(0.10)
                self.filters.bias.zero_()
        if kind == "dynamic":
            self.input = nn.Linear(F.BASIS, w)
            self.conditioner = nn.Linear(w, 2 * w * len(F.LAYERS))
            self.now = nn.ModuleList(nn.Linear(w, w) for _ in F.LAYERS)
            self.then = nn.ModuleList(nn.Linear(w, w, bias=False) for _ in F.LAYERS)
            self.output = nn.Linear(w, 3)
        self.register_buffer("sign", torch.tensor(F.SIGN), persistent=False)
        self.register_buffer("scale", torch.tensor(F.SCALE), persistent=False)

    def forecast(self, z, x):
        if self.kind == "recurrent":
            bias = z[:, None, :].expand(-1, x.shape[1], -1)
            y, _ = self.step(torch.cat((x, bias), dim=-1), z.unsqueeze(0).contiguous())
            return self.output(fn.silu(self.project(torch.cat((y, x), dim=-1))))
        weights = self.filters(z).reshape(-1, F.BASIS, 3)
        raw = x @ weights
        if self.kind == "dynamic":
            modulation = self.conditioner(z).reshape(-1, len(F.LAYERS), 2, F.WIDTH)
            h = fn.silu(self.input(x))
            for i, (lag, layer, past) in enumerate(
                zip(F.LAYERS, self.now, self.then, strict=True)
            ):
                y = layer(h)
                if x.shape[1] > lag:
                    y = y + fn.pad(past(h[:, :-lag]), (0, 0, lag, 0))
                h = h + fn.silu(y + modulation[:, i, 0, None]) * torch.sigmoid(
                    modulation[:, i, 1, None]
                )
            raw = raw + self.output(h)
        return raw

    def forward(self, batch):
        x = batch.history.flatten(0, 1)
        meta = batch.stats.flatten(0, 1)
        future = batch.candidate.flatten(0, 1)
        _, h = self.encode(x)
        z = torch.tanh(self.seed(torch.cat((h[0], meta), dim=-1)))
        raw = self.forecast(z, future).reshape(
            len(batch.history), 2, future.shape[1], 3
        )
        y = 0.5 * (raw[:, 0] + self.sign * raw[:, 1])
        return batch.anchor + y * self.scale * batch.activity

    def arrays(self):
        return {
            k: v.detach().cpu().numpy().copy() for k, v in self.state_dict().items()
        }
