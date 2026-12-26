"""Learn structure from depth. Optional in-batch alignment loss."""

from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F


def network():
    return nn.Sequential(
        nn.Conv2d(4, 16, 4, stride=2, padding=1),
        nn.SiLU(),
        nn.Conv2d(16, 24, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(24, 24, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(24, 16, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(16, 1, 1),
    )


def loss(logit, truth, w, paired):
    logits = logit.flatten(1)
    target = truth.flatten(1)
    weight = w.flatten(1)
    f = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    sparse = (f * weight * (1 + 4 * target)).sum() / weight.sum().clamp_min(1.0)
    pred = logits.sigmoid()
    area = pred.square() @ weight.T + (target.square() * weight).sum(1)[None]
    match = (2 * (pred @ (target * weight).T) + 3.0) / (area + 3.0)
    objective = sparse + 0.3 * (1 - match.diagonal()).mean()
    if paired:
        labels = torch.arange(len(truth), device=truth.device)
        score = 16.0 * match
        objective = objective + 0.025 * (
            F.cross_entropy(score, labels) + F.cross_entropy(score.T, labels)
        )
    return objective
