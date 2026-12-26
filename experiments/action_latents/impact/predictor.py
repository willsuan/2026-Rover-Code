"""Side-shared recurrent contact time and trajectory model.

One observation at the fork, then four predictions at the phase boundaries.
No target values enter the network. Every alternative can be scored on its own.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

METHODS = ("single", "split", "strips", "untimed")
XKEYS = ("past", "prior", "logit", "sampled", "surface")
SEEDS = (650513, 650519, 650591)


def side_coordinates(prior):
    return torch.stack((prior, prior * prior.new_tensor([1, -1, -1, 1, 1])), dim=2)


def reflect_history(past):
    x = past[..., [1, 0, 2, 6, 7, 8, 3, 4, 5]]
    x[..., 2].neg_()
    return x


def dense(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


class Dynamics(nn.Module):
    def __init__(self, method, width=48):
        super().__init__()
        if method not in METHODS or width != 48:
            raise ValueError("unknown interaction model")
        self.method = method
        self.history = dense(180, 64, width)
        self.foot = dense(92, 32, 16)
        self.phase = nn.Sequential(
            nn.Linear(2 * 5 * 16 + 5 + 1, width), nn.LayerNorm(width), nn.SiLU()
        )
        self.recurrence = nn.GRU(width, width, batch_first=True)
        self.read = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU())
        self.hazard = dense(width, width, 2)
        self.outcome = dense(width, width, 12)
        self.register_buffer("sign", torch.tensor([1.0, -1.0, -1.0, 1.0, 1.0, 1.0]))
        self.register_buffer("input_scale", torch.tensor([1.0, 3.0, 3.0, 5.0, 10.0]))
        self.register_buffer("movement", torch.tensor([0.12, 0.08, 0.15, 0.12, 0.07]))
        self.register_buffer("spread", torch.tensor([0.005, 0.010, 0.015, 0.022]))

    def forward(self, fields):
        if set(fields) != set(XKEYS):
            raise ValueError("causal fields required")
        past = fields["past"]
        prior = fields["prior"]
        n, k = prior.shape[:2]
        pairs = torch.stack((past, reflect_history(past)), 1).flatten(-2)
        history = self.history(pairs)
        h0 = (
            history[:, None]
            .expand(-1, k, -1, -1)
            .reshape(1, n * k * 2, -1)
            .contiguous()
        )
        terrain = fields["surface"]
        if self.method == "strips":
            terrain = torch.zeros_like(terrain)
        steps = torch.cat((fields["sampled"], terrain), -1)
        # Put the two sides on the same stride, preserving the 100 ms
        # order of the five contact samples per phase.
        tokens = self.foot(steps).transpose(2, 3).reshape(n, k, 2, 4, 5 * 16)
        logit = fields["logit"]
        risk = logit[..., None, None, None].expand(-1, -1, 2, 4, 1)
        inputs = torch.cat(
            (
                tokens,
                tokens.flip(2),
                side_coordinates(prior) * self.input_scale,
                risk * 0.2,
            ),
            -1,
        )
        sequence = self.phase(inputs).flatten(0, 2)
        hidden, _ = self.recurrence(sequence, h0)
        hidden = hidden.reshape(n, k, 2, 4, -1)
        state = self.read(torch.cat((hidden, hidden.flip(2)), dim=-1)) + hidden
        # First event is an unconditional Bernoulli trial and a conditional
        # four-way distribution. Softmax assigns no fictitious event to a
        # drive once the probability of no contact is included.
        hazard = self.hazard(state.mean(2))
        log_odds = logit + hazard[:, :, -1, 0]
        conditional = hazard[..., 1]
        chance = log_odds.sigmoid()
        time = conditional.softmax(-1) * chance[..., None]
        events = torch.cat((time, 1 - chance[..., None]), -1)
        if self.method == "single":
            reached = torch.zeros_like(time)
        elif self.method == "untimed":
            reached = chance[..., None].expand_as(time)
        else:
            reached = time.cumsum(-1).clamp(0, 1)
        raw = self.outcome(state).reshape(n, k, 2, 4, 2, 6)
        side = (raw[:, :, 0] + self.sign * raw[:, :, 1]) * 0.5
        paths = prior[..., None, :] + side[..., :5] * self.movement
        scales = 0.0015 + self.spread[:, None] * F.softplus(side[..., 5])
        weights = torch.stack((1 - reached, reached), dim=-1)
        average = (weights[..., None] * paths).sum(-2)
        return dict(
            physical=average,
            logit=log_odds,
            when=conditional,
            events=events,
            paths=paths,
            scales=scales,
            weights=weights,
        )


def bins(stamp):
    """The last bin includes the final solver endpoint. Only 65535 is censored."""
    if (
        stamp.ndim != 2
        or stamp.dtype not in (torch.int32, torch.int64)
        or ((stamp != 65535) & ((stamp < 0) | (stamp > 2000) | (stamp % 2 != 0))).any()
    ):
        raise ValueError("invalid contact stamps")
    return torch.where(stamp == 65535, 4, (stamp.long() // 500).clamp(max=3))


def scored_component(method, first):
    if method not in METHODS:
        raise ValueError("unknown interaction model")
    phase = torch.arange(4, device=first.device)
    if method == "single":
        return torch.zeros((*first.shape, 4), dtype=torch.long, device=first.device)
    if method == "untimed":
        return (first < 4).long()[..., None].expand(-1, -1, 4)
    return (first[..., None] <= phase).long()


def criterion(net, prediction, y):
    """Use true event codes to score the joint distribution only while fitting."""
    which = scored_component(net.method, y["first"])
    residual = (prediction["paths"] - y["physical"][..., None, :]) / net.movement
    errors = F.smooth_l1_loss(
        residual, torch.zeros_like(residual), beta=0.12, reduction="none"
    ).mean(-1)
    point_error = (residual[..., :2] * net.movement[:2]).norm(dim=-1)
    scale = prediction["scales"]
    # Isotropic radial exponential. Drop log(2*pi) in training only.
    logloss = 2 * scale.log() + point_error / scale
    conditional = (errors + 0.024 * logloss).gather(-1, which[..., None]).squeeze(-1)
    physical = 0.5 * (conditional.mean() + conditional[:, :, -1].mean())
    event = y["first"]
    hit = event < 4
    odds = prediction["logit"]
    risk = F.binary_cross_entropy_with_logits(odds, hit.float())
    timing = (
        F.cross_entropy(
            prediction["when"].reshape(-1, 4),
            event.flatten(),
            ignore_index=4,
            reduction="sum",
        )
        / event.numel()
    )
    mask = hit[:, :, None] & ~hit[:, None, :]
    value = F.softplus(odds[:, None, :] - odds[:, :, None])
    pair = (mask * value).sum() / mask.sum().clamp_min(1)
    total = physical + 0.8 * risk + 0.4 * timing + 0.04 * pair
    return total, dict(conditional=physical, risk=risk, timing=timing, pair=pair)
