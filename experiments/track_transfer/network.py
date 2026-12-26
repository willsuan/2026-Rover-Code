"""Short open-loop forecasts. No observed future is an argument to Predictor."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from action_latents import capacity

from . import recordings as r, mechanics as m


@dataclass(frozen=True)
class Design:
    prior: bool = True
    odometry: bool = True
    latent: bool = False
    constraint: str = "none"

    def __post_init__(self):
        if (
            any(type(v) is not bool for v in (self.prior, self.odometry, self.latent))
            or self.constraint not in ("none", "variance", "sadl")
            or (not self.latent and self.constraint != "none")
        ):
            raise ValueError("invalid observation design")


DESIGNS = {
    "direct": Design(prior=False),
    "physical": Design(),
    "teacher": Design(latent=True),
    "variance": Design(latent=True, constraint="variance"),
    "sadl": Design(latent=True, constraint="sadl"),
    "inertial": Design(odometry=False),
}
WIDTH = 32
LATENT = 12
CHUNK = 5


def tensor(x):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32)


def encode(q, plant, bank, design):
    """Return only inputs. All command-derived features are prefix causal."""
    seen = q if design.odometry else q.intervene("odometry")
    measures = seen.history[:, :, 2:]
    history = seen.history[:, :, :2]
    if design.prior:
        previous = bank.rates(seen)
        prior = plant.rates(seen) if design.odometry else previous.copy()
    else:
        prior = previous = np.zeros((*q.control.shape[:2], 3))
    planned = np.concatenate(
        [q.control, m.delay(seen, 2), m.delay(seen, 4), prior, previous], axis=2
    )
    return {
        "commands": tensor(history),
        "sensors": tensor(measures),
        "proposals": tensor(planned),
    }


def integrate(rates):
    d = r.DT * rates
    end = d[..., 2].cumsum(1)
    start = F.pad(end[:, :-1], (1, 0))
    c, s = start.cos(), start.sin()
    dx = c * d[..., 0] - s * d[..., 1]
    dy = c * d[..., 1] + s * d[..., 0]
    return torch.stack(
        [dx.cumsum(1), dy.cumsum(1), torch.atan2(end.sin(), end.cos())], dim=-1
    )


def layers(x, y, z):
    return nn.Sequential(nn.Linear(x, y), nn.SiLU(), nn.Linear(y, z))


class Instruments(nn.Module):
    """Five body increments and matched angular readings. No action input."""

    def __init__(self):
        super().__init__()
        self.register_buffer("norm", torch.tensor([0.85, 0.16, 1.0, 0.10, 0.12, 1.0]))
        self.body = layers(CHUNK * 6, 48, 24)
        self.project = nn.Sequential(nn.LayerNorm(24), nn.Linear(24, LATENT))

    def forward(self, rates):
        n, t, c = rates.shape
        if c != 6 or t % CHUNK:
            raise ValueError("expect groups of five six-dimensional readings")
        observed = (rates / self.norm).clamp(-3, 3)
        h = self.body(observed.reshape(n, t // CHUNK, CHUNK * 6))
        return h, self.project(h)


class Predictor(nn.Module):
    def __init__(self, design):
        super().__init__()
        self.design = design
        self.encoder = Instruments()
        self.start = layers(2 * LATENT + 2 * r.HISTORY, 48, WIDTH)
        self.gru = nn.GRU(12, WIDTH, batch_first=True)
        self.rate = layers(WIDTH + 12, 32, 3)
        self.predict = layers(WIDTH, 32, LATENT)
        scale = [0.30, 0.12, 0.38] if design.prior else [1.30, 0.35, 1.65]
        self.register_buffer("scale", torch.tensor(scale))
        self.register_buffer("limit", tensor(m.BOUNDS))
        self.register_buffer(
            "plan_scale", torch.tensor([1.0, 2.0] * 3 + [1.0, 0.12, 1.0] * 2)
        )
        with torch.no_grad():
            self.rate[-1].bias.zero_()
            if design.prior:
                self.rate[-1].weight.mul_(0.1)

    def forward(self, commands, sensors, proposals):
        if (
            commands.shape != (len(commands), r.HISTORY, 2)
            or sensors.shape != (len(commands), r.HISTORY, 6)
            or not (1 <= proposals.shape[1] <= r.STEPS)
            or proposals.shape != (len(commands), proposals.shape[1], 12)
        ):
            raise ValueError("observation or plan shape")
        if (not self.design.odometry and torch.any(sensors[:, :, :3] != 0)) or (
            not self.design.prior and torch.any(proposals[:, :, 6:] != 0)
        ):
            raise ValueError("disabled observation")
        h, z = self.encoder(sensors)
        combined = torch.cat((z.flatten(1), commands.flatten(1)), dim=1)
        start = self.start(combined).tanh().unsqueeze(0)
        encoded = proposals / self.plan_scale
        state, _ = self.gru(encoded, start)
        correction = self.rate(torch.cat((state, encoded), dim=2)).tanh() * self.scale
        raw = proposals[:, :, 6:9] + correction
        rates = torch.maximum(torch.minimum(raw, self.limit), -self.limit)
        return {
            "pose": integrate(rates),
            "rates": rates,
            "latent": self.predict(state[:, CHUNK - 1 :: CHUNK]),
            "observed": h,
            "projected": z,
        }


def objective(result, truth, measurements, design, target, step):
    # Robust physical losses use radians and metres. Pose is relative to
    # the starting frame. There is no correction with a measured endpoint.
    difference = result["pose"] - truth
    xy = difference[:, :, :2]
    angle = difference[:, :, 2]
    yaw = torch.atan2(angle.sin(), angle.cos())
    distance = (xy.square().sum(-1) + 0.01**2).sqrt() - 0.01
    bearing = torch.hypot(yaw, torch.full_like(yaw, 0.02)) - 0.02
    geometric = distance + 0.28 * bearing
    rates = F.smooth_l1_loss(result["rates"], measurements[:, :, :3], beta=0.12)
    main = 0.5 * (geometric.mean() + geometric[:, -1].mean()) + 0.12 * rates
    terms = {"motion": main}
    if design.latent:
        if target is None:
            raise ValueError("missing target encoder")
        with torch.no_grad():
            _, z = target(measurements)
        latent = F.smooth_l1_loss(result["latent"], z, beta=0.35)
        index = step % 2
        cost = capacity.regularize(
            result["observed"][:, index],
            result["projected"][:, index],
            design.constraint,
        )
        terms.update(future=0.08 * latent, dispersion=0.025 * cost)
    return terms


@torch.no_grad()
def average(target, source, decay=0.99):
    if not 0 <= decay < 1:
        raise ValueError("moving average")
    for w, u in zip(target.parameters(), source.parameters(), strict=True):
        w.lerp_(u, 1 - decay)
