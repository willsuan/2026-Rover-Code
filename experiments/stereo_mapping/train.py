"""Fit the robust affine and dynamic-kernel controls on offline CPU arrays."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rover_replay.records import canonical, seal
from . import collect, filter
from .rays import INPUT

SEED = 9017
EPOCHS = 18
BATCH = 4096
RATE = 0.003


def normalize(x):
    return dict(
        center=x.mean(axis=0, dtype=float).astype(np.float32),
        spread=x.std(axis=0, dtype=float).clip(min=0.01).astype(np.float32),
    )


def linear(x, y):
    """Ridge-regularized reweighting toward absolute error."""
    params = normalize(x)
    z = np.clip((x - params["center"]) / params["spread"], -6, 6)
    z = np.column_stack((z, np.ones(len(x), np.float32)))

    def solve(target, weight):
        lhs = np.eye(z.shape[1]) * 1e-4 * len(z)
        lhs[-1, -1] = 0
        rhs = np.zeros(z.shape[1])
        for start in range(0, len(z), 32768):
            chunk = slice(start, start + 32768)
            a = z[chunk].astype(float)
            weighted = a.T * weight[chunk]
            lhs += weighted @ a
            rhs += weighted @ target[chunk]
        return np.linalg.solve(lhs, rhs).astype(np.float32)

    weights = np.ones_like(y)
    for _ in range(8):
        coef = solve(y - x[:, 0], weights)
        error = y - np.clip(x[:, 0] + np.clip(z @ coef, -60, 60), 0, 255)
        weights = 1 / np.sqrt(1 + (error / 2) ** 2)
    scale = solve(np.log(np.abs(error) + 0.5), np.ones_like(y))
    scale[-1] += np.log(
        max(1e-3, float(np.mean(np.abs(error) / np.exp(np.clip(z @ scale, -0.7, 4.3)))))
    )
    return filter.Model("linear", dict(**params, affine=np.column_stack((coef, scale))))


class Kernel(nn.Module):
    """Convex local appearance mixture with bounded sensor-response correction."""

    def __init__(self, kind, statistics):
        super().__init__()
        if kind not in ("patch", "temporal"):
            raise ValueError("kernel model")
        self.kind = kind
        self.neighbours = filter.taps(kind)
        self.register_buffer("center", torch.from_numpy(statistics["center"]))
        self.register_buffer("spread", torch.from_numpy(statistics["spread"]))
        n, h = filter.dimensions(kind), filter.WIDTH
        self.layers = nn.Sequential(
            nn.Linear(n, h),
            nn.ReLU(),
            nn.Linear(h, h),
            nn.ReLU(),
            nn.Linear(h, len(self.neighbours) + 3),
        )
        with torch.no_grad():
            self.layers[-1].bias.zero_()
            self.layers[-1].bias[0] = 2.0

    def forward(self, x):
        z = (x[:, : len(self.center)] - self.center) / self.spread
        values = self.layers(z.clamp(-6, 6))
        prob = torch.softmax(values[:, :-2], dim=1)
        residual = (prob[:, 1:] * x[:, self.neighbours]).sum(dim=1)
        mean = x[:, 0] + residual + 12 * torch.tanh(values[:, -2])
        log_scale = (1.8 + values[:, -1]).clamp(-0.7, 4.3)
        return mean.clamp(0, 255), log_scale

    def export(self):
        params = {k: v.detach().numpy().copy() for k, v in self.named_buffers()}
        for i, layer in enumerate(self.layers[::2], 1):
            params[f"w{i}"] = layer.weight.detach().numpy().T.copy()
            params[f"b{i}"] = layer.bias.detach().numpy().copy()
        return filter.Model(self.kind, params)


def fit(kind, training, validation, epochs=EPOCHS):
    x, y = training
    a, b = validation
    if kind == "linear":
        model = linear(x, y)
        mae = np.mean(np.abs(model.predict(a).intensity - b))
        return model, [float(mae)]
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED + 1)
    net = Kernel(kind, normalize(x[:, : filter.dimensions(kind)]))
    opt = torch.optim.AdamW(net.parameters(), lr=RATE, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0003)
    X, Y, A, B = map(torch.from_numpy, (x, y, a, b))
    history = []
    for epoch in range(epochs):
        for idx in torch.randperm(len(x), generator=rng).split(BATCH):
            opt.zero_grad(set_to_none=True)
            mean, log_scale = net(X[idx])
            error = mean - Y[idx]
            mae = torch.sqrt(error.square() + 0.25)
            scale_loss = mae.detach() * torch.exp(-log_scale) + log_scale
            loss = (mae / 6 + 0.12 * scale_loss).mean()
            loss.backward()
            opt.step()
        schedule.step()
        with torch.no_grad():
            mu, _ = net(A)
            score = float((mu - B).abs().mean())
        if not np.isfinite(score):
            raise ValueError("nonfinite validation loss")
        if not history or score < min(history):
            best = net.export()
        history.append(score)
    checked = np.mean(np.abs(best.predict(a).intensity - b))
    if abs(checked - min(history)) > 2e-5:
        raise ValueError("CPU export mismatch")
    return best, history


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("model", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x, y, train_id = collect.read(a.directory / "fit", "fit")
    v, w, dev_id = collect.read(a.directory / "dev", "dev")
    bundle = dict(
        version=1,
        columns=list(INPUT),
        training=train_id,
        validation=dev_id,
        samples=[len(y), len(w)],
        models={},
        epochs={},
        numpy=np.__version__,
        torch=str(torch.__version__),
        batch=BATCH,
        rate=RATE,
        seed=SEED,
    )
    for kind in filter.KINDS:
        model, history = fit(kind, (x, y), (v, w))
        print(kind, min(history), flush=True)
        bundle["models"][kind] = model.export()
        bundle["epochs"][kind] = history
    seal(a.model, canonical(bundle))
    print("sha256", filter.load(a.model)[1])


if __name__ == "__main__":
    main()
