"""Learn how to identify a local response from past motion, end to end.

The closed-form update consumes only past actions and sensor readings.
A decoder applies the resulting fixed context to arbitrary action prefixes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from .features import features
from .motion import body_increments, sides
from .observations import DT, FUTURE
from .response import Population

KINDS = ("blind", "fixed", "linear", "adaptive")


@dataclass(frozen=True)
class Recipe:
    kind: str = "adaptive"
    width: int = 48
    epochs: int = 40
    batch: int = 256
    lr: float = 0.004
    seed: int = 457
    mirror: bool = True
    noise: float = 1.0

    def __post_init__(self):
        if (
            self.kind not in KINDS
            or type(self.width) is not int
            or not 8 <= self.width <= 256
            or type(self.epochs) is not int
            or not 1 <= self.epochs <= 500
            or type(self.batch) is not int
            or not 4 <= self.batch <= 4096
            or not 1e-5 <= self.lr <= 0.1
            or type(self.seed) is not int
            or not 0 <= self.seed < 2**31
            or type(self.mirror) is not bool
            or not 0 <= self.noise <= 10
        ):
            raise ValueError("mobility recipe")


class Sample(NamedTuple):
    past: torch.Tensor
    readings: torch.Tensor
    future: torch.Tensor
    field: torch.Tensor
    path: torch.Tensor

    def take(self, idx):
        return Sample(*(x[idx] for x in self))


def samples(data, lags, device="cpu"):
    target = data.target
    x = features(data.query, lags)
    y = np.concatenate(
        [
            sides(target.encoder),
            target.velocity[:, :, 2:3],
            body_increments(target.path),
        ],
        axis=2,
    )
    return Sample(
        *(
            torch.as_tensor(a, device=device, dtype=torch.float32)
            for a in (*x, y, target.path)
        )
    )


def augment(batch, flip, noise):
    n = len(batch.past)
    d = batch.past.device
    p, y, u, field, path = batch
    if flip:
        swapped = torch.rand((n, 1, 1), device=d) < 0.5
        sign = torch.where(swapped, -1.0, 1.0)

        def commands(x):
            mirror = x.reshape(n, x.shape[1], -1, 2).flip(-1).reshape(x.shape)
            return torch.where(swapped, mirror, x)

        def outputs(x):
            return torch.cat(
                [
                    torch.where(swapped, x[:, :, [1, 0]], x[:, :, :2]),
                    x[:, :, 2:3] * sign,
                ],
                dim=-1,
            )

        def poses(x):
            return torch.cat([x[:, :, :1], x[:, :, 1:] * sign], dim=-1)

        p, u = commands(p), commands(u)
        y = outputs(y)
        path = poses(path)
        field = torch.cat([outputs(field), poses(field[:, :, 3:])], dim=-1)
    if noise:
        # Independent per-sample perturbation plus a smaller fixed offset
        # for this history. Training labels stay untouched.
        scale = y.new_tensor([0.004, 0.004, 0.009]) * noise
        y = y + scale * (torch.randn_like(y) + 0.4 * torch.randn_like(y[:, :1]))
    return Sample(p, y, u, field, path)


def integrate(twist):
    vx, vy, omega = twist.unbind(-1)
    a = DT * omega
    yaw = torch.cumsum(a, dim=1)
    mid = yaw - 0.5 * a
    gain = DT * torch.sinc(a / (2 * math.pi))
    c, s = gain * torch.cos(mid), gain * torch.sin(mid)
    return torch.stack(
        [torch.cumsum(c * vx - s * vy, 1), torch.cumsum(s * vx + c * vy, 1), yaw], -1
    )


class Adaptive(nn.Module):
    """Low-rank response adaptation with optional nonlinear residual."""

    def __init__(self, prior: Population, *, kind="adaptive", width=48):
        super().__init__()
        prior.validate()
        if kind not in KINDS:
            raise ValueError("adaptation variant")
        self.kind = kind
        self.rank = prior.modes.shape[-1]
        self.p = len(prior.mean)
        self.register_buffer("prior", torch.as_tensor(prior.mean, dtype=torch.float32))
        self.register_buffer("basis", torch.as_tensor(prior.modes, dtype=torch.float32))
        self.register_buffer("noise", torch.as_tensor(prior.noise, dtype=torch.float32))
        self.register_buffer("identity", torch.eye(self.rank), persistent=False)
        self.shift = nn.Parameter(
            torch.zeros_like(self.prior), requires_grad=kind != "fixed"
        )
        self.rotation = nn.Parameter(
            torch.zeros_like(self.basis), requires_grad=kind in ("adaptive", "linear")
        )
        self.reliability = nn.Parameter(
            torch.zeros(3), requires_grad=kind in ("adaptive", "linear")
        )
        if kind != "linear":
            self.residual = nn.Sequential(
                nn.Linear(self.rank + self.p + 6, width),
                nn.SiLU(),
                nn.Linear(width, width),
                nn.SiLU(),
                nn.Linear(width, 6),
            )
            nn.init.zeros_(self.residual[4].bias)
            nn.init.normal_(self.residual[4].weight, std=0.015)

    def parameters_for_replay(self):
        mean = self.prior + 0.025 * self.shift
        basis = self.basis + 0.008 * self.rotation
        scale = 0.5 * torch.exp(self.reliability.clamp(-2.0, 2.0)) / self.noise
        return mean, basis, scale

    def identify(self, past, readings):
        mean, modes, weight = self.parameters_for_replay()
        n = len(past)
        if self.kind == "blind":
            return past.new_zeros((n, self.rank)), mean.expand(n, -1, -1)
        difference = readings - torch.matmul(past, mean[:, :3])
        sensitivity = torch.matmul(past, modes[:, :3].reshape(self.p, -1))
        a = (sensitivity.reshape(n, -1, 3, self.rank) * weight[:, None]).reshape(
            n, -1, self.rank
        )
        b = (difference * weight).reshape(n, -1, 1)
        # IRLS. The same response coordinates explain the past measurements
        # and determine the forward body twist for future requests.
        wt = a
        for _ in range(2):
            trans = wt.transpose(1, 2)
            z = torch.linalg.solve(
                torch.bmm(trans, a) + self.identity, torch.bmm(trans, b)
            )
            error = b - torch.bmm(a, z)
            wt = a * (1.25 / torch.abs(error).clamp(min=1.25))
        z = z.squeeze(-1)
        coeff = mean + torch.matmul(z, modes.reshape(-1, self.rank).T).reshape(
            n, self.p, 6
        )
        return z, coeff

    def decode(self, z, coeff, u):
        y = torch.bmm(u, coeff)
        if self.kind != "linear":
            inputs = torch.cat([u, y, z[:, None, :].expand(-1, u.shape[1], -1)], dim=2)
            # The model has a finite action memory. As the input history
            # decays to zero, so must the learned residual.
            gate = (u.abs().amax(2, keepdim=True) * 4.0).clamp(max=1.0)
            y = y + 0.1 * gate * self.residual(inputs)
        path = integrate(y[:, :, 3:])
        return path, y

    def forward(self, past, readings, future):
        return self.decode(*self.identify(past, readings), future)


def loss(model, batch):
    path, field = model(*batch[:3])
    delta = path - batch.path
    smooth = torch.sqrt(delta.square() + 0.002**2)
    cumulative = smooth.mean()
    endpoint = smooth[:, FUTURE - 1].mean()
    steps = torch.sqrt((batch.field - field).square() + 0.008**2)
    return (
        20 * (cumulative + endpoint)
        + 4 * steps[:, :, 3:].mean()
        + 1.5 * steps[:, :, :3].mean()
    )


def validation(model, batch, chunk=512):
    model.eval()
    total = []
    with torch.inference_mode():
        for i in range(0, len(batch.past), chunk):
            group = batch.take(slice(i, i + chunk))
            path, _ = model(*group[:3])
            error = path - group.path
            dist = torch.linalg.vector_norm(error[:, :, :2], dim=-1)
            yaw = error[:, FUTURE - 1, 2]
            angle = torch.abs(torch.atan2(torch.sin(yaw), torch.cos(yaw)))
            total.append(
                torch.stack([dist[:, FUTURE - 1], angle, dist[:, :FUTURE].mean(1)], -1)
            )
    x, y, z = map(float, torch.cat(total).double().mean(0).tolist())
    return dict(position_m=x, yaw_rad=y, average_m=z, objective=x + y + 0.25 * z)
