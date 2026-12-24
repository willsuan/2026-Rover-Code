"""Small epipolar predictor. Training uses only numeric arrays on an offline host."""

from __future__ import annotations
import math

import numpy as np
import torch
from torch import nn

from .dataset import OFFSETS
from .predict import DIM, S, NETS, check_weights, predict


def normalize(x):
    center = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    spread = x.std(axis=0, dtype=np.float64).clip(min=0.01).astype(np.float32)
    return dict(center=center, spread=spread)


def linear(data):
    """Robust fit of conditional intensity correction and its dispersion."""
    x = data["inputs"]
    y = data["targets"][:, len(OFFSETS) // 2] - x[:, 3]
    params = normalize(x)
    z = np.clip((x - params["center"]) / params["spread"], -6.0, 6.0)
    z = np.column_stack((z, np.ones(len(z), np.float32)))
    eye = np.eye(z.shape[1])
    eye[-1, -1] = 0

    def solve(target, weights):
        lhs = np.zeros_like(eye)
        rhs = np.zeros(len(eye))
        for start in range(0, len(z), 32768):
            section = slice(start, start + 32768)
            a = z[section].astype(float)
            weighted = a.T * weights[section]
            lhs += weighted @ a
            rhs += weighted @ target[section].astype(float)
        return np.linalg.solve(lhs + 1e-4 * len(x) * eye, rhs).astype(np.float32)

    w = np.ones_like(y)
    for _ in range(6):
        beta = solve(y, w)
        error = y - np.clip(z @ beta, -30, 30)
        w = 1 / np.sqrt(1 + (error / 2.0) ** 2)
    # Shape from log absolute residuals. Fit a single scale multiplier by
    # maximum likelihood for a Laplace distribution on the same training set.
    log_b = solve(np.log(abs(error) + 0.5), np.ones_like(y))
    k = np.mean(abs(error) / np.exp(np.clip(z @ log_b, -0.5, 4.3)))
    log_b[-1] += math.log(max(1e-3, float(k)))
    params.update(correction=beta, dispersion=log_b)
    check_weights("linear", 0, params)
    return params


class Camera(nn.Module):
    def __init__(self, kind, width, parameters):
        super().__init__()
        if kind not in NETS:
            raise ValueError("neural camera kind")
        self.kind = kind
        self.register_buffer("center", torch.from_numpy(parameters["center"]))
        self.register_buffer("spread", torch.from_numpy(parameters["spread"]))
        self.surface = nn.Linear(S, width)
        self.mix = nn.Linear(width, width)
        self.depth = nn.Linear(width, 1)
        self.view = nn.Linear(width + DIM - S, width)
        self.head = nn.Linear(width, 3)
        nn.init.zeros_(self.depth.weight)
        nn.init.zeros_(self.depth.bias)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        z = ((x - self.center) / self.spread).clamp(-6, 6)
        h = torch.relu(self.mix(torch.relu(self.surface(z[:, :S]))))
        delta = torch.tanh(self.depth(h).squeeze(1))
        if self.kind == "appearance":
            delta = torch.zeros_like(delta)
        motion = z[:, S:] if self.kind != "static" else torch.zeros_like(z[:, S:])
        light, bias, spread = self.head(
            torch.relu(self.view(torch.cat((h, motion), 1)))
        ).unbind(1)
        contrast = (x[:, 5] + x[:, 6]) / 4
        gray = x[:, 3] - torch.sigmoid(light - 1.0) * contrast + 10.0 * torch.tanh(bias)
        scale = 0.5 + torch.exp(torch.clamp(spread + 1.8, -2.5, 4.3))
        return delta, gray.clamp(0, 255), scale

    def export(self):
        return {
            name: t.detach().cpu().numpy().copy()
            for name, t in self.state_dict().items()
        }


def interpolate(targets, delta):
    """Piecewise-linear surrogate for exact bilinear samples on an epipolar arc."""
    t = (1 + delta) * ((len(OFFSETS) - 1) / 2)
    j = t.floor().long().clamp(0, len(OFFSETS) - 2)
    u = t - j
    a = targets.gather(1, j[:, None])[:, 0]
    b = targets.gather(1, (j + 1)[:, None])[:, 0]
    return a + u * (b - a)


def loss(model, x, y, penalty=0.12):
    d, mean, scale = model(x)
    e = interpolate(y, d) - mean
    return (
        (e.square() + 0.25).sqrt() / scale + torch.log(2 * scale) + penalty * d.square()
    ).mean()


def metrics(error, scale, delta):
    return dict(
        mae=float(error.mean(dtype=float)),
        nll=float((error / scale + np.log(2 * scale)).mean(dtype=float)),
        rms_offset=float(np.sqrt((delta**2).mean(dtype=float))),
    )


def evaluate(kind, params, data):
    mid = (len(OFFSETS) - 1) / 2
    values = []
    for i in range(0, len(data["inputs"]), 16384):
        r = slice(i, i + 16384)
        y = data["targets"][r]
        result = predict(kind, params, data["inputs"][r])
        t = mid * (1 + result.delta)
        j = np.clip(t.astype(int), 0, len(OFFSETS) - 2)
        u = t - j
        k = np.arange(len(j))
        label = (1 - u) * y[k, j] + u * y[k, j + 1]
        values.append(
            np.column_stack((abs(label - result.mean), result.scale, result.delta))
        )
    return metrics(*np.concatenate(values).T)


def fit(recipe, training, dev, *, device="cpu", progress=None):
    kind, width = recipe["kind"], recipe["width"]
    if kind == "linear":
        w = linear(training)
        linear_score = evaluate(kind, w, dev)
        return w, [dict(epoch=0, **linear_score)]
    seed, epochs, size = recipe["seed"], recipe["epochs"], recipe["batch"]
    torch.manual_seed(seed)
    rng = torch.Generator(device="cpu").manual_seed(seed + 1)
    model = Camera(kind, width, normalize(training["inputs"])).to(device)
    x, y = (torch.from_numpy(training[k]).to(device) for k in ("inputs", "targets"))
    a, b = (torch.from_numpy(dev[k]).to(device) for k in ("inputs", "targets"))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=recipe["rate"], weight_decay=0.001
    )
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.0001
    )
    best, log, winner = math.inf, [], None
    for epoch in range(1, epochs + 1):
        model.train()
        total = torch.zeros((), device=device, dtype=torch.float64)
        order = torch.randperm(len(x), generator=rng).to(device)
        for index in order.split(size):
            optimizer.zero_grad(set_to_none=True)
            objective = loss(model, x[index], y[index], recipe["penalty"])
            objective.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 2.0, error_if_nonfinite=True
            )
            optimizer.step()
            total += objective.detach() * len(index)
        decay.step()
        model.eval()
        with torch.no_grad():
            points = []
            for xdev, ydev in zip(a.split(16384), b.split(16384), strict=True):
                delta, mean, scale = model(xdev)
                err = (interpolate(ydev, delta) - mean).abs()
                points.append(torch.stack((err, scale, delta), 1))
            stats = metrics(*torch.cat(points).cpu().numpy().T)
        row = dict(epoch=epoch, training=float(total.item() / len(x)), **stats)
        if not all(math.isfinite(v) for v in row.values()):
            raise ValueError("non-finite loss")
        log.append(row)
        if progress:
            progress(row)
        if row["nll"] < best:
            best = row["nll"]
            winner = model.export()
    check_weights(kind, width, winner)
    return winner, log
