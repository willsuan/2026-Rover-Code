"""Learn competing side hazards from paired, right-censored motion traces."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .predict import FEATURES, HIDDEN, WINDOW, NEURAL


class Survival(nn.Module):
    def __init__(self, *, blind=False):
        super().__init__()
        self.blind = blind
        self.patch = nn.Linear(FEATURES, HIDDEN)
        self.context = nn.Linear((2 * WINDOW + 2) * HIDDEN, HIDDEN)
        self.refine = nn.Linear(HIDDEN, HIDDEN)
        self.out = nn.Linear(HIDDEN, 1)
        nn.init.constant_(self.out.bias, -6.5)

    def forward(self, x):
        if self.blind:
            x = torch.cat((torch.zeros_like(x[..., :-8]), x[..., -8:]), dim=-1)
        a = F.silu(self.patch(x))
        padded = F.pad(a, (0, 0, 0, 0, WINDOW, WINDOW))
        local = [padded[:, i : i + 20] for i in range(2 * WINDOW + 1)]
        local.append(a.flip(2))
        y = F.silu(self.context(torch.cat(local, dim=-1)))
        y = y + F.silu(self.refine(y))
        return F.softplus(self.out(y).squeeze(-1)).sum(-1)


def loss(rates, events, *, paired):
    """Each row of labels corresponds to seven alternatives from one scene."""
    r = rates.reshape(*events.shape, 20)
    time = torch.arange(20, device=rates.device)
    label = events[..., None]
    # For an event in bin k, pay survival to k, then log of the
    # conditional probability in bin k. Ignore everything after k.
    survival = (r * (time < label)).sum(-1)
    log_hit = torch.log((-torch.expm1(-r)).clamp_min(1e-20))
    first = survival - (log_hit * (time == label)).sum(-1)
    total = r.sum(-1)
    ever = events < 20
    end = torch.where(ever, -torch.log((-torch.expm1(-total)).clamp_min(1e-20)), total)
    value = first.mean() + 0.5 * end.mean()
    if paired:
        # Include only discordant ordered pairs. Each contributing scene
        # gets equal mass regardless of the number of discordant siblings.
        a = torch.log(total.clamp_min(1e-20))
        mask = ever[:, :, None] & ~ever[:, None, :]
        discord = F.softplus(a[:, None, :] - a[:, :, None]) * mask
        count = mask.sum((1, 2))
        ranking = (discord.sum((1, 2)) / count.clamp_min(1)).sum() / (
            count > 0
        ).sum().clamp_min(1)
        value = value + 0.08 * ranking
    return value


def tensors(data, device):
    return (
        torch.from_numpy(data.timeline).to(device),
        torch.from_numpy(data.event).to(device=device, dtype=torch.long),
    )


@torch.no_grad()
def validate(model, examples, batch):
    model.eval()
    x, events = examples
    rate = torch.cat([model(row.flatten(0, 1)) for row in x.split(batch)])
    actual = (events < 20).flatten().double()
    p = -torch.expm1(-rate.double().sum(-1))
    return dict(
        brier=float((p - actual).square().mean()),
        likelihood=float(loss(rate, events, paired=False)),
        average=float(p.mean()),
    ), rate.cpu().numpy()


def fit(train, dev, name, *, seed, epochs, device, batch, step, progress=None):
    if name not in NEURAL:
        raise ValueError("neural variant")
    torch.manual_seed(seed)
    examples = tensors(train, device)
    validation = tensors(dev, device)
    model = Survival(blind=name == "blind").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=step, weight_decay=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=step * 0.08
    )
    selected = None
    curves = []
    features, events = examples
    groups = len(features)
    for epoch in range(1, epochs + 1):
        model.train()
        objective = torch.zeros((), device=device)
        for ids in torch.randperm(groups, device=device).split(batch):
            optimizer.zero_grad(set_to_none=True)
            estimates = model(features.index_select(0, ids).flatten(0, 1))
            value = loss(
                estimates, events.index_select(0, ids), paired=name.startswith("paired")
            )
            value.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            objective += value.detach() * len(ids)
        schedule.step()
        metrics, rates = validate(model, validation, batch)
        row = dict(epoch=epoch, training=float(objective) / groups, **metrics)
        if progress:
            progress(row)
        curves.append(row)
        if selected is None or row["brier"] < selected:
            selected = row["brier"]
            best = {
                k: v.detach().cpu().numpy().copy()
                for k, v in model.state_dict().items()
            }
            expected = rates.copy()
    return best, curves, expected
