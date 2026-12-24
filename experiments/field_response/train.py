"""Fit independent recurrent dynamics on the source surfaces. CPU only."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn
from response_study import predict as gru
from rover_dynamics import predict as affine
from wheel_localization.export import encode

from . import data as D, reader as R, base as B, metrics as M


@dataclass(frozen=True)
class Settings:
    epochs: int = 96
    batch: int = 64
    rate: float = 0.004
    decay: float = 0.002
    soft: float = 0.02


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        w = R.WIDTH
        self.init = nn.Linear(R.START, w)
        self.memory = nn.GRU(R.VARS, w, batch_first=True)
        self.layer = nn.Linear(w + R.VARS, w)
        self.out = nn.Linear(w, 3)

    def forward(self, initial, features, anchor, amplitude):
        h = torch.tanh(self.init(initial))[None].contiguous()
        state, _ = self.memory(features, h)
        x = torch.nn.functional.silu(self.layer(torch.cat([state, features], dim=2)))
        return anchor + amplitude * torch.tanh(self.out(x))


def integrate(y):
    angle = y[..., 2] * D.DT
    last = torch.cumsum(angle, dim=1)
    mid = last - 0.5 * angle
    factor = D.DT * torch.sinc(angle / (2 * np.pi))
    c, s = torch.cos(mid) * factor, torch.sin(mid) * factor
    x = torch.cumsum(c * y[..., 0] - s * y[..., 1], dim=1)
    z = torch.cumsum(s * y[..., 0] + c * y[..., 1], dim=1)
    return torch.stack([x, z, last], dim=2)


def training_loss(robot, delta, soft):
    # The yaw penalties follow the chord of the nominal half-track circle.
    dx, dy, theta = delta.unbind(-1)
    error = (dx**2 + dy**2 + (robot.width * torch.sin(0.5 * theta)) ** 2) / (
        robot.speed * D.STEPS * D.DT
    ) ** 2
    rho = torch.sqrt(soft**2 + error) - soft
    return 0.35 * rho.mean() + 0.65 * rho[:, -1].mean()


def deterministic():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def batch(q, model, kind):
    return tuple(torch.from_numpy(x) for x in R.encode(q, model, kind))


def fit(train, dev, model, key, kind, seed, *, pilot=False):
    if (
        train.split != "fit"
        or dev.split != "dev"
        or seed not in R.SEEDS
        or train.request.vehicle != dev.request.vehicle
    ):
        raise ValueError("invalid fit and development partitions")
    robot = train.request.robot
    torch.manual_seed(seed)
    cfg = Settings(epochs=4) if pilot else Settings()
    a = batch(train.request, model, kind)
    b = batch(dev.request, model, kind)
    y = torch.from_numpy(train.target.astype("f4"))
    net = Network()
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.rate, weight_decay=cfg.decay)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epochs, eta_min=0.00015)
    history = []
    best = None
    for epoch in range(1, cfg.epochs + 1):
        net.train()
        total = 0.0
        for indices in torch.randperm(len(y)).split(cfg.batch):
            estimate = integrate(net(*(x[indices] for x in a)))
            loss = training_loss(robot, estimate - y[indices], cfg.soft)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite objective")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach()) * len(indices)
        decay.step()
        net.eval()
        with torch.inference_mode():
            velocity = net(*b)
            path = integrate(velocity).numpy()
            checked = M.score(dev, path)
            history.append(dict(loss=total / len(y), development=checked))
            if best is None or checked < best[0]:
                best = (
                    checked,
                    epoch,
                    {k: encode(v.numpy()) for k, v in net.state_dict().items()},
                    velocity.numpy(),
                    path,
                )
    score, epoch, weights, velocity, path = best
    candidate = R.Network(model, kind, R.decode(weights))
    exported = candidate.predict(dev.request)
    gap = float(np.max(np.abs(exported - path)))
    err = float(np.max(np.abs(velocity - candidate.velocity(dev.request))))
    if gap > 1.0e-4 or err > 1.0e-4:
        raise ValueError("CPU reader differs")
    return dict(
        format="drive-response-1",
        pilot=pilot,
        source=key,
        seed=seed,
        kind=kind,
        base=model.document(),
        config=asdict(cfg),
        epoch=epoch,
        history=history,
        weights=weights,
        code=B.identity(sys.modules[__name__], B, affine, gru),
        torch=str(torch.__version__),
        numpy=str(np.__version__),
        validation=dict(
            velocity=err, trajectory=gap, framework=score, reader=M.score(dev, exported)
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "base", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("vehicles", nargs="+", choices=tuple(D.ROBOTS))
    p.add_argument("--kinds", nargs="+", choices=R.KINDS, default=R.KINDS)
    p.add_argument("--seeds", nargs="+", type=int, choices=R.SEEDS, default=R.SEEDS)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    deterministic()
    for robot in args.vehicles:
        model, _, key = B.load(args.base, robot)
        train, dev = (D.load(args.data, robot, part) for part in ("fit", "dev"))
        for kind in args.kinds:
            for seed in args.seeds:
                start = perf_counter()
                result = fit(train, dev, model, key, kind, seed, pilot=args.pilot)
                tag = B.save(R.path(args.out, robot, kind, seed), result, args.verify)
                print(
                    robot,
                    kind,
                    seed,
                    result["epoch"],
                    round(result["validation"]["reader"], 6),
                    tag,
                    round(perf_counter() - start, 2),
                    flush=True,
                )


if __name__ == "__main__":
    main()
