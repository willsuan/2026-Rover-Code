"""A low-dimensional shared draw across forty multi-exposure patches.

Keep the original mean and independent Gaussian. Only the residual distribution
changes. The random variables associated with each local mean are separated
from the detail by a regression under the frozen Gaussian law.
"""

from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import nn
from . import field, views, distances


def level(x):
    return x.unflatten(-1, (4, 27)).mean(-1)


def tile_rms(x):
    return x.unflatten(-1, (4, 27)).square().mean(-1)


def component_scale(z, high):
    return (z.unflatten(-1, (4, 27)) * high[..., None]).flatten(-2)


class Basis(nn.Module):
    """Separate four brightness components with an exact right inverse."""

    def __init__(self, base):
        super().__init__()
        color = base.after.color.double()
        cov = color.T @ color
        average = level(torch.eye(108, dtype=color.dtype))
        gram = average.T @ cov @ average
        local = torch.linalg.cholesky(gram)
        lift = torch.linalg.solve(gram, average.T @ cov)
        if not torch.allclose(lift @ average, torch.eye(4, dtype=color.dtype)):
            raise ValueError("singular brightness projection")
        residual = cov - lift.T @ gram @ lift
        self.register_buffer("lift", lift.float())
        self.register_buffer("white", torch.linalg.inv(local.T).float())
        self.register_buffer("low_var", gram.diagonal().float().clone())
        self.register_buffer("high_var", level(residual.diagonal()).float())
        if torch.any(self.low_var <= 0) or torch.any(self.high_var <= 0):
            raise ValueError("nonpositive residual variance")

    def separate(self, v):
        y = level(v)
        return y, v - y @ self.lift

    def join(self, y, b):
        return b + y @ self.lift

    def moments(self, error):
        u, details = self.separate(error)
        return torch.cat(
            [u.square() / self.low_var, tile_rms(details) / self.high_var], -1
        )


@torch.no_grad()
def evidence(base, d):
    """Everything here is available before the first proposed motor request."""
    n = len(d["camera"])
    if d["warp"].shape != (n, 7, 4, 15, 24, 3) or d["actions"].shape != (n, 7, 28):
        raise ValueError("camera and proposal shapes")
    hidden = base.mean.context(d)
    mu = base.mean.read(hidden)
    rel = views.tiles(
        (d["camera"] - d["rows"].squeeze(1)) / d["scale"][:, None, None, None, None]
    )
    contrast = tile_rms(rel).sqrt()[:, None].expand(-1, 7, -1, -1)
    visibility = (
        d["seen"]
        .unflatten(-2, (5, 3))
        .unflatten(-1, (8, 3))
        .mean((-3, -1))
        .flatten(-2)
        .transpose(-1, -2)
    )
    xy = base.mean.context.position[:, None].expand(n, 7, -1, -1)
    features = torch.cat((hidden, level(mu), contrast, visibility, xy, xy.square()), -1)
    if features.shape != (n, 7, 40, 80) or not torch.isfinite(features).all():
        raise ValueError("invalid causal features")
    return features, mu


class Scales(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(80, 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU(), nn.Linear(24, 8)
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)
        self.register_buffer("offset", torch.zeros(80))
        self.register_buffer("divisor", torch.ones(80))

    def forward(self, x):
        normalized = ((x - self.offset) / self.divisor).clamp(-8, 8)
        return 2 * self.layers(normalized).tanh()

    def loss(self, x, target):
        log = self(x)
        return (log + 0.5 * target * torch.exp(-2 * log)).mean()


@dataclass(frozen=True)
class Matrix:
    features: torch.Tensor
    relative_energy: torch.Tensor
    brightness: torch.Tensor

    def __len__(self):
        return len(self.brightness)


def lower_factor(v):
    """Second moment about the original center with a 2% diagonal shrinkage."""
    if (
        v.ndim != 4
        or v.shape[1:] != (7, 40, 4)
        or not len(v)
        or not torch.isfinite(v).all()
    ):
        raise ValueError("invalid clip matrix")
    flat = v.flatten(2).flatten(0, 1).double()
    moment = (flat.T @ flat) / len(flat)
    return torch.linalg.cholesky(
        0.98 * moment
        + 0.02 * moment.diagonal().diag()
        + 1e-6 * torch.eye(160, dtype=flat.dtype)
    ).float()


class Joint(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.basis = Basis(base)
        self.scales = Scales()
        self.register_buffer("coherent", torch.zeros(160, 160))
        self.register_buffer("scaled", torch.zeros(160, 160))

    @torch.no_grad()
    def calibrate(self, table, steps=32):
        # Both covariance estimates use fit histories only. The second model
        # restores magnitude *after* sampling the standardized joint field.
        self.coherent.copy_(lower_factor(table.brightness))
        normalized = torch.empty_like(table.brightness)
        for i in range(0, len(table), steps):
            sl = slice(i, i + steps)
            log = self.scales(table.features[sl])[..., :4]
            normalized[sl] = table.brightness[sl] * (-log).exp()
        self.scaled.copy_(lower_factor(normalized))

    def draw(self, base, x, noise):
        if (
            noise.shape != (distances.DRAWS, len(x), 1, 40, 108)
            or x.shape[1:] != (7, 40, 80)
            or not torch.isfinite(noise).all()
        ):
            raise ValueError("draw and candidate dimensions")
        if (
            not (self.coherent.diagonal() > 0).all()
            or not (self.scaled.diagonal() > 0).all()
        ):
            raise ValueError("fit spatial covariance before drawing")
        origin = base.after.center
        gaussian = base.after.unpack(noise)
        low, high = self.basis.separate(gaussian - origin)
        z = (low @ self.basis.white).flatten(-2)
        correlated = (z @ self.coherent.T).unflatten(-1, (40, 4))
        standardized = (z @ self.scaled.T).unflatten(-1, (40, 4))
        lo, hi = self.scales(x).exp().chunk(2, -1)
        detail = component_scale(high, hi)
        return dict(
            gaussian=gaussian,
            covariance=origin + self.basis.join(correlated, high),
            local=origin + self.basis.join(low * lo, detail),
            combined=origin + self.basis.join(standardized * lo, detail),
        )


@torch.no_grad()
def sample_variants(base, model, d, noise):
    x, mu = evidence(base, d)
    variants = model.draw(base, x, noise)
    return {name: field.add(d, mu + draw) for name, draw in variants.items()}


@torch.no_grad()
def training_matrix(base, model, data, steps=32):
    if data.part not in ("fit", "dev") or data.fault != "clean" or not len(data):
        raise ValueError("fit or clean development only")
    x = torch.empty((len(data), 7, 40, 80))
    power = torch.empty((len(data), 7, 40, 8))
    y = torch.empty((len(data), 7, 40, 4))
    for i in range(0, len(data), steps):
        sl = slice(i, i + steps)
        d, target = data.batch(sl)
        inputs, mu = evidence(base, d)
        delta = field.subtract(d, target) - mu - base.after.center
        x[sl] = inputs
        power[sl] = model.basis.moments(delta)
        y[sl] = level(delta)
    if not all(torch.isfinite(t).all() for t in (x, power, y)):
        raise ValueError("non-finite fit")
    return Matrix(x, power, y)
