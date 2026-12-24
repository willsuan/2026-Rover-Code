"""Trainable temporal or pointwise model over full historical windows."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .evidence import channels, CHANNELS, odds
from .metrics import selection
from .predict import DILATIONS, shape
from .signals import PRIMARY


@dataclass(frozen=True)
class Recipe:
    kind: str = "temporal"
    width: int = 32
    epochs: int = 50
    batch: int = 256
    lr: float = 0.003
    seed: int = 229
    hard: float = 0.0

    def __post_init__(self):
        shape(self.width, self.kind)
        if (
            type(self.epochs) is not int
            or not 1 <= self.epochs <= 500
            or type(self.batch) is not int
            or not 16 <= self.batch <= 2048
            or not 1e-5 <= self.lr <= 0.05
            or type(self.seed) is not int
            or not 0 <= self.seed < 2**31
            or not 0 <= self.hard <= 1
        ):
            raise ValueError("training settings")


class Monitor(nn.Module):
    def __init__(self, recipe):
        super().__init__()
        self.temporal = recipe.kind == "temporal"
        layers = []
        before = CHANNELS
        for _ in DILATIONS:
            layers.append(nn.Linear(before * (3 if self.temporal else 1), recipe.width))
            before = recipe.width
        self.filters = nn.ModuleList(layers)
        self.head = nn.Sequential(
            nn.Linear(2 * recipe.width, recipe.width),
            nn.SiLU(),
            nn.Linear(recipe.width, len(PRIMARY)),
        )

    def forward(self, x):
        y = x.clamp(-12, 12)
        for i, (d, layer) in enumerate(zip(DILATIONS, self.filters, strict=True)):
            if self.temporal:
                a = F.pad(y, (0, 0, d, d))
                inputs = torch.cat((a[:, : -2 * d], y, a[:, 2 * d :]), dim=2)
            else:
                inputs = y
            out = F.silu(layer(inputs))
            y = out if i == 0 else y + out
        return self.head(torch.cat((y.mean(1), y.amax(1)), dim=1))


def loss(z, y, hard):
    value = F.cross_entropy(z, y)
    if hard:
        # Challenge the highest scoring healthy windows. The class balance
        # here is deliberately artificial and is not used in calibration.
        score = torch.logsumexp(z[:, 1:], dim=1) - z[:, 0]
        good = score[y == 0]
        bad = score[y != 0]
        if len(good) and len(bad):
            difficult = good.topk(max(1, len(good) // 25)).values
            value = value + hard * F.softplus(difficult[:, None] - bad[None, :]).mean()
    return value


def vectorize(history, kernel, device):
    return torch.from_numpy(channels(history, kernel)).to(device)


@torch.no_grad()
def validate(model, x):
    model.eval()
    logits = torch.cat([model(batch) for batch in x.split(512)])
    if not torch.isfinite(logits).all():
        raise ValueError("invalid diagnostic scores")
    n = len(x) // len(PRIMARY)
    labels = torch.arange(len(PRIMARY), device=x.device).repeat_interleave(n)
    ce = F.cross_entropy(logits, labels)
    values = odds(logits.cpu().numpy()).reshape(len(PRIMARY), n)
    return dict(development=float(ce), **selection(values))


def train_epoch(model, optimizer, signals, labels, recipe):
    model.train()
    total = torch.zeros((), device=signals.device)
    for i in torch.randperm(len(labels), device=signals.device).split(recipe.batch):
        optimizer.zero_grad(set_to_none=True)
        value = loss(model(signals[i]), labels[i], recipe.hard)
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.5, error_if_nonfinite=True)
        optimizer.step()
        total += value.detach() * len(i)
    return float(total) / len(labels)


def target(row):
    # Use development detection as the main score, with a small penalty for
    # poorly concentrated class scores. Never report this as test sensitivity.
    return row["detection"] - 0.02 * row["development"]
