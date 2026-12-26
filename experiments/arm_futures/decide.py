"""Rank allowed observations and release indices. No arm target is emitted."""

from __future__ import annotations

from dataclasses import dataclass
import torch
from . import models as M

SINGLE = {k + "_single": k for k in ("latent", "direct", "residual")}
METHODS = ("first", "geometry", "ridge", *M.KINDS, *SINGLE)


@dataclass(frozen=True)
class Prediction:
    score: torch.Tensor
    terminal: torch.Tensor | None = None
    spread: torch.Tensor | None = None
    events: torch.Tensor | None = None
    drift: torch.Tensor | None = None

    def choice(self, mask):
        if self.score.shape[::2] != mask.shape or not torch.isfinite(self.score).all():
            raise ValueError("invalid prediction")
        selected = self.score.masked_fill(~mask[:, None, :], -torch.inf).argmax(-1)
        return torch.where(mask.any(1, keepdim=True), selected, -1)


@torch.inference_mode()
def predict(policies, method, obs, goals):
    if (
        goals.ndim != 3
        or goals.shape[0] != len(obs.state)
        or goals.shape[-1] != 2
        or not torch.isfinite(goals).all()
        or goals.norm(dim=-1).max() > 1.5
    ):
        raise ValueError("unsupported release marker")
    if method == "first":
        return Prediction(goals.new_zeros((*goals.shape[:2], obs.mask.shape[1])))
    if method in ("geometry", "ridge"):
        xy = obs.actions[..., 2:]
        if method == "ridge":
            xy = xy + M.lean(obs) @ policies.ridge
        score = (
            -(goals[:, :, None, :] - xy[:, None, :, :]).square().sum(-1) / M.TEMPERATURE
        )
        return Prediction(score, xy * M.UNIT)
    parent = SINGLE.get(method, method)
    if parent not in M.KINDS:
        raise ValueError("unknown release comparison")
    scores, events, points = [], [], []
    members = policies.models[parent]
    for model in members[:1] if method in SINGLE else members:
        s, e, p, _ = model(obs, goals)
        scores.append(s)
        events.append(e)
        if p is not None:
            points.append(p * M.UNIT)
    e = torch.stack(events)
    terminal = spread = None
    if points:
        xy = torch.stack(points)
        terminal = xy.mean(0)
        if len(points) > 1:
            spread = xy.var(0, unbiased=False).sum(-1).sqrt()
    return Prediction(
        torch.stack(scores).mean(0),
        terminal,
        spread,
        e[..., :3].sigmoid().mean(0),
        e[..., 3].mean(0).clamp_min(0) * 5.0,
    )


def select(policies, method, obs, goals):
    """Return a proposed bank index, or -1 where no release choice exists."""
    return predict(policies, method, obs, goals).choice(obs.mask)
