"""Conditional rectified flow over joint clips of 3x3 RGB blocks.

A Gaussian velocity is factored out analytically. This makes zero learned
velocity an exact, full-rank Gaussian sampler even with only one solver step.
"""

from __future__ import annotations

import torch
from torch import nn
from . import views


def norm(d):
    return d["scale"][:, None, None, None]


def anchor(d):
    return views.tiles(views.baseline(d, "blend"))


def subtract(d, frames):
    return (views.tiles(frames.float()) - anchor(d)) / norm(d)


def add(d, tiles):
    return views.raster(anchor(d) + norm(d) * tiles).clamp(0, 255)


class Transform(nn.Module):
    """Training-only linear decorrelation, no compression or learned decoder."""

    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(108))
        self.register_buffer("color", torch.eye(108))
        self.register_buffer("white", torch.eye(108))

    @torch.no_grad()
    def estimate(self, partials):
        count = 0
        total = torch.zeros(108, dtype=torch.float64)
        second = torch.zeros(108, 108, dtype=torch.float64)
        for item in partials:
            rows = item.detach().reshape(-1, 108).to(total)
            total += rows.sum(0)
            count += len(rows)
            second += rows.T @ rows
        if count < 108 or not torch.isfinite(second).all():
            raise ValueError("invalid residual statistics")
        mu = total / count
        cov = second / count - mu[:, None] * mu[None, :]
        # Preserve all RGB dimensions even for nearly grayscale material.
        lower = torch.linalg.cholesky(
            cov + 0.0001 * torch.eye(108, dtype=torch.float64)
        )
        self.center.copy_(mu)
        self.color.copy_(lower.T)
        self.white.copy_(torch.linalg.inv(lower.T))
        return self

    def pack(self, x):
        return (x - self.center) @ self.white

    def unpack(self, x):
        return x @ self.color + self.center


def summary(tiles):
    return tiles.unflatten(-1, (4, 3, 3, 3)).mean((-3, -2)).flatten(-2)


class Context(nn.Module):
    """Causal observations are shared across candidates. No slot embeddings."""

    def __init__(self, width):
        super().__init__()
        self.past = nn.Linear(41, width)
        self.choice = nn.Linear(28, width)
        self.projected = nn.Linear(108 + 12 + 4, width)
        self.hist = nn.Linear(12 + 12 + 3 + 2, width)
        self.mix = nn.Sequential(nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.local = nn.Linear(width, width, bias=False)
        self.global_mix = nn.Linear(width, width, bias=False)
        self.post = nn.Sequential(nn.SiLU(), nn.Linear(width, width))
        y, x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, 5), torch.linspace(-1.0, 1.0, 8), indexing="ij"
        )
        self.register_buffer("position", torch.stack((x, y), -1).reshape(1, 40, 2))
        # One-hop average, excluding the tile itself and wrapping no edges.
        pts = torch.stack(
            torch.meshgrid(torch.arange(5), torch.arange(8), indexing="ij"), -1
        ).reshape(40, 2)
        edges = ((pts[:, None] - pts[None, :]).abs().sum(-1) == 1).float()
        self.register_buffer("adjacent", edges / edges.sum(-1, keepdim=True))

    def forward(self, d):
        b = len(d["camera"])
        row = d["rows"].squeeze(1)
        h = views.tiles((d["camera"] - 128.0) / 64.0)
        rel = views.tiles((d["camera"] - row) / d["scale"][:, None, None, None, None])
        local = self.hist(
            torch.cat(
                (summary(h), summary(rel), d["depth"], self.position.expand(b, -1, -1)),
                -1,
            )
        )
        ext = self.past(torch.cat((d["rates"], d["environment"]), -1))
        query = self.choice(d["actions"])
        v = views.tiles(d["warp"] - d["rows"]) / norm(d)
        seen = (
            d["seen"]
            .unflatten(-2, (5, 3))
            .unflatten(-1, (8, 3))
            .mean((-3, -1))
            .flatten(-2)
            .transpose(-1, -2)
        )
        warp = self.projected(torch.cat((v, summary(v), seen), -1))
        x = self.mix(warp + local[:, None] + query[:, :, None] + ext[:, None, None])
        pooled = self.global_mix(x.mean(-2, keepdim=True))
        return x + self.post(self.local(self.adjacent @ x) + pooled)


class Mean(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.context = Context(width)
        self.read = nn.Sequential(nn.SiLU(), nn.Linear(width, 108))

    def forward(self, d):
        return self.read(self.context(d))


def noise_std(t):
    return ((1 - t).square() + t.square()).sqrt()


def straight(z, y, t):
    """Conditional velocity after dividing by the independent Gaussian scale."""
    scale = noise_std(t)
    x = (1 - t) * z + t * y
    baseline = (2 * t - 1) / scale.square() * x
    return x / scale, (y - z) - baseline


class Flow(nn.Module):
    def __init__(self, width=80):
        super().__init__()
        self.context = Context(width)
        self.state = nn.Linear(108, width)
        self.phase = nn.Sequential(
            nn.Linear(3, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.blocks = nn.Sequential(
            nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.velocity = nn.Sequential(nn.SiLU(), nn.Linear(width, 108))
        nn.init.zeros_(self.velocity[-1].weight)
        nn.init.zeros_(self.velocity[-1].bias)

    def forward(self, context, x, t):
        phase = self.phase(
            torch.cat(
                (2 * t - 1, (2 * t - 1).square(), torch.sin(2 * torch.pi * t)), -1
            )
        )
        h = self.state(x) + context + phase
        return self.velocity(h + self.blocks(h))

    def loss(self, d, target):
        y = target
        z = torch.randn_like(y)
        t = torch.rand(len(y), 1, 1, 1, dtype=y.dtype, device=y.device)
        x, velocity = straight(z, y, t)
        return (self(self.context(d), x, t) - velocity).square().mean()

    def draw(self, context, noise, steps):
        """Explicit state update with midpoint times in scaled coordinates."""
        if (
            type(steps) is not int
            or not 1 <= steps <= 64
            or noise.ndim != 5
            or noise.shape[2:] != (1, 40, 108)
            or noise.shape[1] != context.shape[0]
        ):
            raise ValueError("noise or step count")
        y = noise
        for i in range(steps):
            t = y.new_full((1, 1, 1, 1, 1), (i + 0.5) / steps)
            y = y + self(context, y, t) / (steps * noise_std(t))
        return y
