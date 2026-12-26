"""Supervised and self-predictive terms. No post-decision value enters World."""

from __future__ import annotations
import torch
from torch.nn import functional as F
from . import capacity, network


def distances(endpoint, goals):
    delta = endpoint[:, None] - goals[None, :, None]
    yaw = delta[..., 2]
    return delta[..., :2].norm(dim=-1) + 0.4 * torch.atan2(yaw.sin(), yaw.cos()).abs()


def terms(model, result, y, teacher, goals, step, *, tutor=None):
    target = y["physical"]
    delta = (result["physical"] - target) / model.deltas
    error = F.smooth_l1_loss(
        delta, torch.zeros_like(delta), beta=0.12, reduction="none"
    )
    per = error.mean((0, 1, 3))
    path = 0.5 * (per.mean() + per[-1])
    danger = y["contact"].float()
    risk = F.binary_cross_entropy_with_logits(result["logit"], danger)
    # Discourage ranking a struck sibling below an event-free alternative.
    mask = y["contact"][:, :, None] & ~y["contact"][:, None, :]
    diff = result["logit"][:, None, :] - result["logit"][:, :, None]
    pair = (F.softplus(diff) * mask).sum() / mask.sum().clamp_min(1)
    goals_cost = distances(target[:, :, -1, :3], goals)
    safe_cost = goals_cost + 5 * danger[:, None]
    action = F.cross_entropy(
        result["direct"].flatten(0, 1), (-safe_cost / 0.035).softmax(-1).flatten(0, 1)
    )
    values = F.smooth_l1_loss(result["cost"], goals_cost, beta=0.05)
    loss = path + 0.7 * risk + 0.04 * pair + 0.08 * action + 0.25 * values
    report = dict(path=path, risk=risk, pair=pair, actor=action, search=values)
    if model.design.joint:
        z = network.target(teacher, y)
        # The loss on within-start differences prevents a scene mean from
        # scoring as well as an accurate action-dependent embedding.
        pred = result["latent"]

        def centered(x):
            return x - x.mean(1, keepdim=True)

        latent = F.smooth_l1_loss(pred, z, beta=0.5) + 0.5 * F.smooth_l1_loss(
            centered(pred), centered(z), beta=0.12
        )
        pos = step % 4
        constraint = capacity.regularize(
            result["encoder"][:, pos],
            result["projection"][:, pos],
            model.design.regularizer,
        )
        loss = loss + 0.3 * latent + constraint
        report.update(embedding=latent, regularizer=constraint)
    if tutor is not None:
        # The teacher distribution was computed on fitting starts only.
        hint = F.smooth_l1_loss(
            result["physical"] / model.deltas,
            tutor["physical"] / model.deltas,
            beta=0.12,
        )
        soft = F.binary_cross_entropy_with_logits(result["logit"], tutor["probability"])
        policy = F.cross_entropy(
            result["direct"].flatten(0, 1), tutor["policy"].flatten(0, 1)
        )
        loss = loss + 0.5 * hint + 0.35 * soft + 0.04 * policy
        report.update(hint=hint, soft=soft)
    return loss, report
