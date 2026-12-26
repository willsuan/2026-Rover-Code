"""Small goal-conditioned and action-conditioned CPU models.

Only the outcome encoder, its moving average and the training losses can
see the achieved goal. Inference supplies a requested marker instead.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import candidates as C

UNIT = 12.0  # mm, local wrist frame
TEMPERATURE = 2 * (5.0 / UNIT) ** 2
KINDS = (
    "direct",
    "latent",
    "residual",
    "blind",
    "no_image",
    "no_history",
    "no_metric",
    "distilled",
)
LATENT = ("latent", "no_image", "no_history", "no_metric")
DIM = 8
LEAN = C.STATE + C.HISTORY[1] + 1 + 4
# Fixed world-coordinate markers, independent of either the camera or command set.
MARKERS = np.array(
    [(0.0, 0.0)]
    + [
        (r * math.cos(t), r * math.sin(t))
        for r, offset in ((6.0, 0.0), (12.0, math.pi / 6))
        for t in np.arange(6) * math.pi / 3 + offset
    ],
    np.float32,
)


def requested(states):
    """Rotate the same support-plane markers into the known release frame."""
    t = torch.atan2(states[:, 3], states[:, 2]) + states[:, 4]
    c, s = torch.cos(t), torch.sin(t)
    rot = torch.stack([c, -s, s, c], 1).reshape(-1, 2, 2)
    return (torch.as_tensor(MARKERS) / UNIT) @ rot


def random_goals(n):
    angle = torch.rand(n, 8, 1) * (2 * math.pi)
    radius = torch.rand(n, 8, 1).sqrt() * 1.15
    radius[:, 0] = 0.0
    return torch.cat((angle.cos(), angle.sin()), 2) * radius


def lean(obs):
    """Measured geometry, average slide history and release controls."""
    state = torch.cat(
        (obs.state, obs.history.mean(1), torch.ones_like(obs.state[:, :1])), 1
    )
    return torch.cat((state[:, None, :].expand(-1, C.K, -1), obs.actions), -1)


@dataclass(frozen=True)
class Observations:
    state: torch.Tensor
    images: torch.Tensor
    history: torch.Tensor
    actions: torch.Tensor
    mask: torch.Tensor

    @classmethod
    def from_arrays(cls, state, images, history, actions, mask):
        """No label, future, episode number or random seed in this interface."""
        n = len(state)
        for v, shape in (
            (state, (C.STATE,)),
            (images, C.IMAGE),
            (history, C.HISTORY),
            (actions, (C.K, 4)),
            (mask, (C.K,)),
        ):
            if v.shape != (n, *shape) or not np.isfinite(v).all():
                raise ValueError("unexpected policy input")
        if mask.dtype != np.bool_:
            raise ValueError("candidate mask")
        return cls(
            *(
                torch.as_tensor(v, dtype=torch.float32)
                for v in (state, images, history)
            ),
            torch.as_tensor(actions, dtype=torch.float32) / UNIT,
            torch.as_tensor(mask),
        )

    def select(self, indices):
        return Observations(
            *(
                x[indices]
                for x in (
                    self.state,
                    self.images,
                    self.history,
                    self.actions,
                    self.mask,
                )
            )
        )


class Context(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        # The two eyes share weights and their ordering cannot change the pool.
        self.camera = nn.Sequential(
            nn.Conv2d(4, 6, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AvgPool2d((4, 6)),
            nn.Flatten(),
        )
        self.pair = nn.Sequential(nn.Linear(96, 10), nn.Tanh())
        self.history = nn.Sequential(nn.Linear(72, 12), nn.Tanh())
        self.state = nn.Sequential(nn.Linear(C.STATE + 22, 32), nn.SiLU())
        self.command = nn.Sequential(
            nn.Linear(36, 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU()
        )

    def forward(self, obs):
        n = len(obs.state)
        if self.kind == "no_image":
            visual = obs.state.new_zeros(n, 10)
        else:
            left, right = (
                self.camera(obs.images.flatten(0, 1)).reshape(n, 2, -1).unbind(1)
            )
            visual = self.pair(torch.cat([0.5 * (left + right), abs(left - right)], 1))
        history = (
            obs.state.new_zeros(n, 12)
            if self.kind == "no_history"
            else self.history(obs.history.flatten(1))
        )
        h = self.state(torch.cat((obs.state, visual, history), dim=1))
        a = obs.actions if self.kind != "blind" else torch.zeros_like(obs.actions)
        return self.command(torch.cat([h[:, None, :].expand(-1, C.K, -1), a], dim=2))


def head(n, m, zero=False):
    out = nn.Linear(n, m)
    if zero:
        nn.init.zeros_(out.weight)
        nn.init.zeros_(out.bias)
    return out


class Model(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in KINDS:
            raise ValueError("unknown policy")
        self.kind = kind
        if kind == "distilled":
            self.context = nn.Sequential(head(LEAN, 12), nn.SiLU())
            self.events = head(12, 4)
            self.delta = head(12, 2, True)
            return
        self.context = Context(kind)
        self.events = head(24, 4)
        if kind == "direct":
            self.policy = nn.Sequential(head(29, 24), nn.SiLU(), head(24, 1, True))
        elif kind in LATENT:
            self.encode = nn.Sequential(head(2, 24), nn.SiLU(), head(24, DIM))
            self.target = copy.deepcopy(self.encode).requires_grad_(False)
            self.future = head(24, DIM, True)
            self.probe = nn.Sequential(head(DIM, 16), nn.SiLU(), head(16, 2))
        else:
            self.delta = head(24, 2, True)

    @torch.no_grad()
    def average(self):
        if self.kind in LATENT:
            for t, e in zip(
                self.target.parameters(), self.encode.parameters(), strict=True
            ):
                t.lerp_(e, 0.05)

    def forward(self, obs, goals):
        """Score each proposed release from the pre-branch observations."""
        h = self.context(lean(obs) if self.kind == "distilled" else obs)
        events = self.events(h)
        expected = obs.actions[..., 2:]
        p = z = None
        if self.kind == "direct":
            # Direct utility correction with a geometric baseline. It never
            # encodes a future goal or evaluates a predicted terminal pose.
            x = goals[:, :, None, :].expand(-1, -1, C.K, -1)
            state = h[:, None, :, :].expand(-1, x.shape[1], -1, -1)
            difference = x - expected[:, None, :, :]
            distance = difference.square().sum(-1)
            value = self.policy(
                torch.cat([state, x, difference, distance[..., None]], -1)
            )
            score = value.squeeze(-1) - distance / TEMPERATURE
        elif self.kind in LATENT:
            z = self.target(expected) + self.future(h)
            p = self.probe(z.detach())  # diagnostics only
            dz = z[:, None, :, :] - self.target(goals)[:, :, None, :]
            score = -dz.square().sum(-1) / TEMPERATURE
        else:
            p = self.delta(h)
            if self.kind != "blind":
                p = p + expected
            score = (
                -(p[:, None, :, :] - goals[:, :, None, :]).square().sum(-1)
                / TEMPERATURE
            )
        # A learned event score can favor an already legal alternative.
        # It cannot override the independent mechanical preconditions.
        score = score + F.logsigmoid(events[..., 0])[:, None, :]
        return score, events, p, z


def normalize(labels):
    y = labels.clone()
    y[..., :2] /= UNIT
    y[..., 5] /= 5.0
    return y


def supervised(model, obs, y, goals):
    """Training targets are kept separate from every forward call."""
    if model.kind == "distilled":
        raise ValueError("student cannot consume physical labels")
    scores, events, p, z = model(obs, goals)
    ok = (y[..., 2] > 0.5) & obs.mask
    if not obs.mask.any():
        raise ValueError("no decision in batch")
    event = F.binary_cross_entropy_with_logits(
        events[obs.mask][:, :3], y[obs.mask][:, 2:5]
    )
    moving = obs.mask & (y[..., 6] > 0.5)
    drift = (
        F.smooth_l1_loss(events[moving][:, 3], y[moving][:, 5]) if moving.any() else 0.0
    )
    loss = 0.12 * event + 0.08 * drift
    if not ok.any():
        return loss
    truth = y[..., :2]
    if model.kind == "direct":
        distance = (goals[:, :, None, :] - truth[:, None, :, :]).square().sum(-1)
        active = ok.any(dim=1)
        teacher = (-distance / TEMPERATURE).masked_fill(~ok[:, None, :], -1.0e4)
        # Soft choices expose both wins and near misses in the same lift.
        value = scores.masked_fill(~obs.mask[:, None, :], -1.0e4)
        return (
            loss
            - (teacher[active].softmax(-1) * value[active].log_softmax(-1))
            .sum(-1)
            .mean()
        )
    if model.kind not in LATENT:
        return loss + F.smooth_l1_loss(p[ok], truth[ok], beta=0.25)
    online = model.encode(truth[ok])
    teacher = model.target(truth[ok])
    # One predictor sees the initial state and an action. The target sees
    # the actual terminal displacement, with no gradient to the predictor.
    error = (z[ok] - teacher).square().sum(-1).mean()
    match = (online - z[ok].detach()).square().sum(-1).mean()
    probe = F.smooth_l1_loss(p[ok], truth[ok], beta=0.25)
    loss = loss + error + 0.25 * match + probe
    if model.kind != "no_metric":
        # Preserve distances to varied requests. This also makes retrieval
        # well defined away from the training goals and discourages collapse.
        desired = goals[:, None, :, :].expand(-1, C.K, -1, -1)[ok]
        actual = (truth[ok][:, None, :] - desired).norm(dim=-1)
        estimated = (online[:, None, :] - model.encode(desired)).norm(dim=-1)
        scale = F.smooth_l1_loss(estimated, actual, beta=0.25)
        loss = loss + 0.8 * scale
    return loss


def imitate(model, teachers, obs, goals):
    """Compress retrieval into a small geometric residual without labels."""
    if (
        model.kind != "distilled"
        or not teachers
        or any(v.kind != "latent" for v in teachers)
    ):
        raise ValueError("unavailable teacher")
    with torch.no_grad():
        predictions = [v(obs, goals) for v in teachers]
        expected = torch.stack([v[0] for v in predictions]).mean(0)
        feedback = torch.stack([v[1] for v in predictions]).mean(0)
        value = expected.masked_fill(~obs.mask[:, None, :], -1.0e4)
    scores, events, _, _ = model(obs, goals)
    student = scores.masked_fill(~obs.mask[:, None, :], -1.0e4)
    entropy = -(value.softmax(-1) * student.log_softmax(-1)).sum(-1).mean()
    signals = F.smooth_l1_loss(events[obs.mask], feedback[obs.mask])
    return entropy + 0.12 * signals
