"""Differentiable short-horizon rollout with a recurrent body-twist correction."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from .context import reflected
from .dataset import DT, STEPS


class Batch(NamedTuple):
    features: torch.Tensor
    baseline: torch.Tensor
    wheel: torch.Tensor
    gate: torch.Tensor
    scales: torch.Tensor
    path_label: torch.Tensor
    wheel_label: torch.Tensor
    weights: torch.Tensor
    observed_wheels: torch.Tensor

    def take(self, idx):
        return Batch(*(v[idx] for v in self))


def examples(models, data, *, mirror, device):
    parts = []
    size = sum(len(d.row) for d in data.values())
    for name, d in data.items():
        model = models[name]
        weight = size / (len(data) * len(d.row))
        for flip in range(1 + int(mirror)):
            query = reflected(d.query) if flip else d.query
            prepared = model.prepare(query)
            reference = d.path[:, 1:] * ([1, -1, -1] if flip else [1, 1, 1])
            wheel = d.wheel[..., ::-1] if flip else d.wheel
            parts.append(
                (
                    prepared.features,
                    prepared.baseline,
                    prepared.wheel,
                    prepared.gate,
                    prepared.scales,
                    reference,
                    wheel / model.nominal.scale,
                    np.full(len(d.row), weight),
                    np.ones(len(d.row)),
                )
            )
    return Batch(
        *(
            torch.as_tensor(np.concatenate(p), dtype=torch.float32, device=device)
            for p in zip(*parts, strict=True)
        )
    )


def integrate_torch(twist):
    vx, vy, omega = twist.unbind(-1)
    angle = omega * DT
    yaw = torch.cumsum(angle, dim=1)
    mid = yaw - angle * 0.5
    # Smooth series for sinc(angle / 2) in the small 50 ms training steps.
    z = (angle * 0.5).square()
    gain = DT * (1 - z / 6 + z.square() / 120 - z.pow(3) / 5040)
    c, s = torch.cos(mid) * gain, torch.sin(mid) * gain
    x = (vx * c - vy * s).cumsum(1)
    y = (vx * s + vy * c).cumsum(1)
    return torch.stack([x, y, yaw], dim=-1)


class Dynamics(nn.Module):
    def __init__(self, channels: int, width: int):
        super().__init__()
        self.initial = nn.Linear(channels, width)
        self.core = nn.GRU(channels, width, batch_first=True)
        self.decode = nn.Sequential(
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 5)
        )
        nn.init.zeros_(self.decode[-1].bias)
        nn.init.normal_(self.decode[-1].weight, std=0.02)

    def forward(self, features, baseline, wheel, gate, scales):
        h = torch.tanh(self.initial(features[:, 0])).unsqueeze(0)
        latent, _ = self.core(features, h)
        corrections = self.decode(latent) * gate.unsqueeze(-1)
        twist = (baseline + corrections[:, :, :3]) * scales.unsqueeze(1)
        return integrate_torch(twist), wheel + corrections[:, :, 3:]


def objective(model, batch, *, path_weight, wheel_weight):
    path, wheel = model(*batch[:5])
    delta = (path - batch.path_label) / batch.scales[:, None]
    # Optimize continuous angle so an erroneous full revolution is penalized.
    pos = (delta[:, :, :2].square().sum(2) + 0.0001).sqrt()
    yaw = (delta[:, :, 2].square() + 0.0001).sqrt()
    state = pos + yaw
    per_row = state[:, -1] + path_weight * state[:, 3 : STEPS - 1 : 4].mean(1)
    aux = ((wheel - batch.wheel_label).square() + 0.0004).sqrt().mean((1, 2))
    return (
        (per_row + wheel_weight * aux * batch.observed_wheels) * batch.weights
    ).mean()
