"""A shared wheel-patch encoder and a temporal correction to planar motion.

The decoder sees one scene at a time. Siblings interact only in the optional
loss used during fitting. Recurrence is forward in time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn

from rover_dynamics.network import integrate
from rover_dynamics.motion import body_increments


@dataclass(frozen=True)
class Recipe:
    vision: bool = True
    paired: float = 0.5
    width: int = 48
    channels: int = 12
    epochs: int = 48
    groups: int = 96
    step: float = 0.003
    mirror: bool = True
    seed: int = 521

    def __post_init__(self):
        if (
            type(self.vision) is not bool
            or type(self.mirror) is not bool
            or type(self.paired) not in (int, float)
            or not 0 <= self.paired <= 5
            or type(self.width) is not int
            or not 8 <= self.width <= 192
            or type(self.channels) is not int
            or not 2 <= self.channels <= 64
            or type(self.epochs) is not int
            or not 1 <= self.epochs <= 500
            or type(self.groups) is not int
            or not 1 <= self.groups <= 1024
            or not 1e-5 <= self.step <= 0.05
            or type(self.seed) is not int
            or not 0 <= self.seed < 2**31
            or (not self.vision and self.paired)
        ):
            raise ValueError("wheel model settings")


class Batch(NamedTuple):
    sensors: torch.Tensor
    dynamics: torch.Tensor
    baseline: torch.Tensor
    path: torch.Tensor
    twist: torch.Tensor
    tilt: torch.Tensor

    def take(self, idx):
        return Batch(*(v[idx] for v in self))

    def groups(self, ids):
        offsets = torch.arange(3, device=self.path.device)
        return self.take((ids[:, None] * 3 + offsets).reshape(-1))


def training(data, device="cpu"):
    if data.plans != 1 or data.split not in ("fit", "dev"):
        raise ValueError("one future per branch in fitting")
    return Batch(
        *(
            torch.as_tensor(a, device=device, dtype=torch.float32)
            for a in (
                data.x.sensors,
                data.x.dynamics,
                data.x.baseline,
                data.path,
                body_increments(data.path),
                data.tilt,
            )
        )
    )


def reflect(b, flip):
    """Flip all three siblings together. The actuator and contact labels follow."""
    if len(b.path) != len(flip) * 3 or flip.dtype != torch.bool or flip.ndim != 1:
        raise ValueError("one reflection per drive")
    mask = flip.repeat_interleave(3)[:, None, None]
    patch = torch.where(
        mask[..., None, None, None],
        b.sensors[:, :, [3, 4, 5, 0, 1, 2]].flip(4),
        b.sensors,
    )
    m = b.dynamics
    mirror = m[:, :, [1, 0, 2, 3, 4, 6, 5, 7]] * m.new_tensor(
        [1, 1, 1, -1, -1, 1, 1, -1]
    )
    dynamics = torch.where(mask, mirror, m)
    factor = torch.where(mask, m.new_tensor([1, -1, -1]), 1.0)
    return Batch(
        patch, dynamics, b.baseline * factor, b.path * factor, b.twist * factor, b.tilt
    )


class WheelModel(nn.Module):
    def __init__(self, recipe: Recipe):
        super().__init__()
        self.vision = recipe.vision
        if recipe.vision:
            self.patch = nn.Sequential(
                nn.Linear(30, 24), nn.SiLU(), nn.Linear(24, recipe.channels), nn.SiLU()
            )
        features = 12 + 6 * recipe.channels if recipe.vision else 12
        self.motion = nn.GRU(features, recipe.width, batch_first=True)
        self.output = nn.Linear(recipe.width, 4)
        nn.init.normal_(self.output.weight, std=0.01)
        nn.init.zeros_(self.output.bias)
        self.register_buffer(
            "scale", torch.tensor([0.25, 0.15, 0.35]), persistent=False
        )

    def forward(self, sensors, dynamics, baseline):
        t = baseline.shape[1]
        dt = torch.arange(1, t + 1, device=baseline.device, dtype=baseline.dtype) / 20
        x = torch.cat(
            [dynamics, baseline, dt[None, :, None].expand(len(baseline), -1, -1)], 2
        )
        if self.vision:
            z, support = sensors.unbind(-1)
            height = (z * 12).clamp(-2, 2) * support
            feature = torch.stack([height, support], dim=-1).flatten(3)
            evidence = self.patch(feature).flatten(2)
            x = torch.cat([x, evidence], 2)
            visible = support.flatten(2).amax(2) > 0
            seen = torch.cumsum(visible.to(baseline.dtype), dim=1) > 0
        hidden, _ = self.motion(x)
        output = self.output(hidden)
        residual = output[:, :, :3] * self.scale
        if self.vision:
            residual = residual * seen.unsqueeze(-1)
        estimate = dynamics[:, :, 2:5] + residual
        path = integrate(estimate)
        if self.vision:
            path = torch.where(seen.unsqueeze(-1), path, baseline)
        # Nonnegative tilt magnitude, radians. A diagnostic auxiliary output.
        tilt = 0.04 * torch.nn.functional.softplus(output[:, :, 3])
        return path, estimate, tilt


def penalty(error):
    return torch.sqrt(error.square() + 0.003**2).mean()


def loss(model, batch, paired):
    path, twist, tilt = model(*batch[:3])
    delta = path - batch.path
    cost = 25 * (penalty(delta) + penalty(delta[:, -1])) + 2.0 * penalty(
        twist - batch.twist
    )
    cost = cost + 2.0 * penalty(tilt - batch.tilt)
    if paired:
        # The error in the terrain effect is exactly the difference in
        # forecast errors between the observed obstacle and its control.
        grouped = delta.reshape(-1, 3, delta.shape[1], 3)
        effect = grouped[:, 1:] - grouped[:, :1]
        cost = cost + 25 * paired * (penalty(effect) + penalty(effect[:, :, -1]))
    return cost


def validation(model, batch):
    model.eval()
    predictions = []
    with torch.inference_mode():
        for i in range(0, len(batch.path), 512):
            b = batch.take(slice(i, i + 512))
            predictions.append(model(*b[:3])[0])
    difference = torch.cat(predictions, 0) - batch.path
    dist = torch.linalg.vector_norm(difference[:, :, :2], dim=-1)
    angle = difference[:, -1, 2]
    wrapped = torch.atan2(angle.sin(), angle.cos()).abs()
    pos = float(dist[:, -1].double().mean())
    yaw = float(wrapped.double().mean())
    avg = float(dist.double().mean())
    return dict(
        objective=pos + yaw + 0.25 * avg, position_m=pos, yaw_rad=yaw, average_m=avg
    )
