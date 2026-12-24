"""Fit a reflection-equivariant recurrent model with optional servo residuals."""

from __future__ import annotations
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from rover_dynamics.motion import body_increments, sides
from rover_dynamics.network import integrate
from rover_dynamics.observations import Query
from . import encoding as enc

READING_SEED = 241541


@dataclass(frozen=True)
class Config:
    kind: str
    width: int = 40
    batch: int = 192
    epochs: int = 56
    learn_rate: float = 0.004
    seed: int = 241733

    def __post_init__(self):
        if (
            self.kind not in enc.KINDS
            or any(
                type(k) is not int
                for k in (self.width, self.batch, self.epochs, self.seed)
            )
            or not 8 <= self.width <= 128
            or not 4 <= self.batch <= 1024
            or not 1 <= self.epochs <= 256
            or not 0 <= self.seed <= 2**32 - 1
            or not 1e-5 <= self.learn_rate <= 0.05
        ):
            raise ValueError("response training parameters")


class Batch(NamedTuple):
    obs: torch.Tensor
    stats: torch.Tensor
    future: torch.Tensor
    prior: torch.Tensor
    gate: torch.Tensor
    fields: torch.Tensor
    pose: torch.Tensor

    def take(self, ids):
        return Batch(*(x[ids] for x in self))


def prepare(data, kind, device):
    if data.split not in ("fit", "dev"):
        raise ValueError("training split required")
    noisy = enc.noisy(data.query.history, READING_SEED + int(data.split == "dev"))
    z = enc.encode(Query(noisy, data.query.plan), kind)
    target = data.target
    fields = np.concatenate(
        (
            sides(target.encoder),
            target.velocity[:, :, 2:3],
            body_increments(target.path),
        ),
        axis=2,
    )

    def pair(a, b):
        return np.stack((a, b), axis=1)

    obs = pair(z.observations, enc.reflect_history(z.observations))
    stats = pair(z.stats, enc.reflect_metadata(z.stats))
    future = pair(z.future, enc.reflect_plan(z.future))
    return Batch(
        *(
            torch.as_tensor(x, device=device, dtype=torch.float32)
            for x in (
                obs,
                stats,
                future,
                z.base,
                enc.activity(z.observations, z.future),
                fields,
                target.path,
            )
        )
    )


class Response(nn.Module):
    """Encode once per view. Predict a shared side rate and signed chassis fields."""

    def __init__(self, cfg: Config):
        super().__init__()
        w = cfg.width
        self.read = nn.GRU(enc.HISTORY_WIDTH, w, batch_first=True)
        self.project = nn.Linear(w + enc.STATS_WIDTH, w)
        self.transition = nn.GRU(enc.FUTURE_WIDTH + w, w, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(w + enc.FUTURE_WIDTH, w), nn.SiLU(), nn.Linear(w, enc.HEAD_WIDTH)
        )
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer(
            "scale", torch.from_numpy(enc.scales(cfg.kind)), persistent=False
        )

    def forward(self, b: Batch):
        obs, z, x, base = b[:4]
        _, h = self.read(obs.flatten(0, 1))
        state = torch.tanh(self.project(torch.cat((h[0], z.flatten(0, 1)), dim=-1)))
        plan = x.flatten(0, 1)
        context = state[:, None].expand(-1, plan.shape[1], -1)
        memory, _ = self.transition(torch.cat((plan, context), dim=-1), state[None])
        result = self.head(torch.cat((memory, plan), dim=-1)).reshape(
            len(x), 2, plan.shape[1], -1
        )
        left, right = result.unbind(1)
        diff = 0.5 * (left - right)
        y = torch.stack(
            (
                left[:, :, 0],
                right[:, :, 0],
                diff[:, :, 1],
                0.5 * (left[:, :, 2] + right[:, :, 2]),
                diff[:, :, 3],
                diff[:, :, 4],
            ),
            dim=-1,
        )
        return base + y * self.scale * b.gate


def loss(prediction, b):
    path = integrate(prediction[:, :, 3:])
    diff = path - b.pose
    # Supervise all future poses and rates, including the commanded stop.
    weight = path.new_tensor([1.0, 1.0, 0.5])
    scales = path.new_tensor([0.7, 0.7, 0.4, 1.0, 1.5, 0.7])
    score = F.smooth_l1_loss(
        diff * weight, torch.zeros_like(diff), beta=0.025, reduction="none"
    )
    error = (prediction - b.fields) * scales
    readings = F.smooth_l1_loss(error, torch.zeros_like(error), beta=0.035)
    return score.mean() + 0.25 * score[:, 19].mean() + 0.35 * readings


@torch.no_grad()
def predict(model, batch, size):
    model.eval()
    rows = []
    for i in range(0, len(batch.obs), size):
        sample = batch.take(slice(i, i + size))
        rows.append(model(sample))
    return torch.cat(rows, dim=0)


def metrics(prediction, poses):
    error = integrate(prediction[:, :, 3:]) - poses
    distance = torch.linalg.vector_norm(error[:, :, :2], dim=-1)
    yaw = error[:, :, 2]
    angle = torch.atan2(torch.sin(yaw), torch.cos(yaw)).abs()
    return dict(
        position=float(distance[:, 19].mean()),
        yaw=float(angle[:, 19].mean()),
        mean=float(distance[:, :20].mean()),
        after_stop=float(distance[:, -1].mean()),
        objective=float((distance[:, 19] + 0.4 * angle[:, 19]).mean()),
    )


def fit(train, dev, config, *, device="cpu", progress=None):
    if (
        train.split != "fit"
        or dev.split != "dev"
        or train.manifest == dev.manifest
        or device not in ("cpu", "cuda")
    ):
        raise ValueError("separate response training and selection sets required")
    torch.manual_seed(config.seed)
    training = prepare(train, config.kind, device)
    validation = prepare(dev, config.kind, device)
    model = Response(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learn_rate, weight_decay=0.001
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.epochs, eta_min=config.learn_rate * 0.08
    )
    best = None
    curve = []
    n = len(training.obs)
    for epoch in range(1, config.epochs + 1):
        model.train()
        total = torch.zeros((), device=device)
        for ids in torch.randperm(n, device=device).split(config.batch):
            optimizer.zero_grad(set_to_none=True)
            b = training.take(ids)
            value = loss(model(b), b)
            value.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            total += value.detach() * len(ids)
        schedule.step()
        expected = predict(model, validation, config.batch)
        row = dict(
            epoch=epoch, train=float(total) / n, **metrics(expected, validation.pose)
        )
        curve.append(row)
        if progress:
            progress(row)
        if best is None or row["objective"] < best:
            selected = {
                k: v.detach().cpu().numpy().copy()
                for k, v in model.state_dict().items()
            }
            reference = expected.detach().cpu().numpy().copy()
            best = row["objective"]
    return selected, curve, reference
