"""An offline action predictor and two distinct ways to request a drive.

Only the candidate-specific tensors in the input dictionary can carry
the future *requests*. The model is permutation equivariant in these
alternatives. Simulated future frames and rates have a separate teacher.
"""

from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import nn


@dataclass(frozen=True)
class Design:
    width: int = 64
    image: str = "small"
    regularizer: str = "sadl"
    wheels: bool = True
    conditional: bool = True
    joint: bool = True
    residual: bool = True
    distill: bool = False

    def __post_init__(self):
        if (
            self.width not in (24, 64)
            or self.image not in ("none", "small", "frozen", "both")
            or self.regularizer not in ("none", "variance", "sig", "sadl")
            or any(
                type(v) is not bool
                for v in (
                    self.wheels,
                    self.conditional,
                    self.joint,
                    self.residual,
                    self.distill,
                )
            )
        ):
            raise ValueError("experimental design")


def dense(a, b, c):
    return nn.Sequential(nn.Linear(a, b), nn.SiLU(), nn.Linear(b, c))


class Sensory(nn.Module):
    """Shared encoder for an image and coincident wheel/gyro rates."""

    def __init__(self):
        super().__init__()
        self.appearance = dense(5 * 8 * 3, 48, 24)
        self.encoder = dense(24 + 7, 48, 32)
        self.project = nn.Sequential(nn.LayerNorm(32), nn.Linear(32, 24))
        self.register_buffer("scale", torch.tensor([0.42] * 6 + [4.0]))

    def forward(self, frame, rates):
        shape = frame.shape[:-3]
        cells = frame.reshape(*shape, 5, 3, 8, 3, 3).mean((-4, -2)).flatten(-3)
        visual = self.appearance(cells)
        h = self.encoder(torch.cat((visual, rates * self.scale), -1))
        return h, self.project(h)


class World(nn.Module):
    def __init__(self, design=Design()):
        super().__init__()
        self.design = design
        w = design.width
        side = 8 if w == 24 else 16
        self.sense = Sensory()
        self.memory = dense(20 * 9, w, w // 2)
        self.map = dense(3 * 12 * 13, w, w // 2)
        self.transfer = None
        image_dim = 0
        if design.image in ("small", "both"):
            image_dim += 4 * 24
        if design.image in ("frozen", "both"):
            self.transfer = nn.Sequential(
                nn.LayerNorm(1024, elementwise_affine=False),
                nn.Flatten(1),
                nn.Linear(3 * 1024, 64),
                nn.SiLU(),
            )
            image_dim += 64
        self.fusion = nn.Sequential(
            nn.Linear(w + image_dim, w), nn.LayerNorm(w), nn.SiLU()
        )
        # All alternatives share these layers. There is no learned slot ID.
        self.leg = dense(50, side + 8, side)
        self.segment = nn.Sequential(
            nn.Linear(10 * side + 10 + 5 + 1, w), nn.LayerNorm(w), nn.SiLU()
        )
        self.predict = nn.GRU(w, w, batch_first=True)
        self.latent = dense(w, w, 24)
        self.motion = dense(w + 24, w, 5)
        self.contact = dense(w + 24, w, 1)
        self.goal = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 16))
        # Direct predicts all seven template logits in one goal-conditioned pass.
        self.actor = dense(w + 4 + 16, w, 7)
        # Search explicitly scores predicted latent trajectories at all goals.
        self.key = dense(4 * 24, w, 16)
        self.register_buffer("deltas", torch.tensor([0.12, 0.08, 0.15, 0.12, 0.07]))
        self.register_buffer("scale", torch.tensor([1.0, 3.0, 3.0, 5.0, 10.0]))

    def observe(self, x):
        hist = x["history"][:, 4::5]
        rates = torch.cat((hist[..., 3:], hist[..., 2:3]), -1)
        h, z = self.sense(x["camera"], rates)
        streams = [self.memory(x["past"].flatten(1)), self.map(x["terrain"].flatten(1))]
        if self.design.image in ("small", "both"):
            streams.append(z.flatten(1))
        if self.transfer is not None:
            streams.append(self.transfer(x["frozen"]))
        return self.fusion(torch.cat(streams, dim=1)), h, z

    def direct(self, x, context, goals):
        # The menu always has one copy of each steering profile. Sort by
        # command, predict the canonical menu once, map back to supplied order.
        steer = x["plans"][:, :, 0, 1] - x["plans"][:, :, 0, 0]
        slot = steer.argsort(1).argsort(1)
        speeds = x["plans"][:, :, 4::5].mean((1, 3))
        scene = torch.cat((context, speeds), dim=1)[:, None].expand(
            -1, goals.size(1), -1
        )
        value = self.actor(torch.cat((scene, goals), -1))
        return value.gather(2, slot[:, None, :].expand_as(value))

    def forward(self, x, goals):
        context, h, z = self.observe(x)
        n, k = x["prior"].shape[:2]
        queries = self.goal(goals)[None].expand(n, -1, -1)
        direct = self.direct(x, context, queries)
        local = self.leg(x["sampled"]).reshape(n, k, 4, -1)
        prior = x["prior"]
        risk = x["logit"]
        actions = x["plans"].reshape(n, k, 4, 10)
        segment = torch.cat(
            (
                local,
                actions,
                prior * self.scale,
                (risk * 0.2)[..., None, None].expand(-1, -1, 4, -1),
            ),
            -1,
        )
        if not self.design.conditional:
            segment = segment.mean(1, keepdim=True).expand_as(segment)
            prior = prior.mean(1, keepdim=True).expand_as(prior)
            risk = risk.mean(1, keepdim=True).expand_as(risk)
            direct = direct.mean(2, keepdim=True).expand_as(direct)
        initial = context[:, None].expand(-1, k, -1).reshape(1, n * k, -1).contiguous()
        dynamics, _ = self.predict(self.segment(segment).flatten(0, 1), initial)
        dynamics = dynamics.reshape(n, k, 4, -1)
        prediction = self.latent(dynamics)
        state = torch.cat((dynamics, prediction), -1)
        output = self.motion(state)
        contact = self.contact(state[:, :, -1]).squeeze(-1)
        if self.design.residual:
            output = prior + output * self.deltas
            contact = contact + risk
        else:
            output = output / self.scale
        key = self.key(prediction.flatten(-2))
        cost = queries @ key.transpose(1, 2)
        return dict(
            physical=output,
            logit=contact,
            latent=prediction,
            direct=direct,
            cost=cost,
            encoder=h,
            projection=z,
        )


@torch.no_grad()
def target(teacher, batch):
    return teacher((batch["views"].float() - 128.0) / 64.0, batch["readings"])[1]


@torch.no_grad()
def update_teacher(teacher, online, tau=0.99):
    for previous, current in zip(
        teacher.parameters(), online.parameters(), strict=True
    ):
        previous.lerp_(current, 1.0 - tau)
