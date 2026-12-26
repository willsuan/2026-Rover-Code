"""Fit a scalar correction or a context-dependent residual on frozen log odds."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .history import FEATURES, LOCAL

WIDTH = 24
EPOCHS = 18


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def normalized(kind, x, p):
    z = np.clip((x - p["center"]) / p["spread"], -6, 6)
    if kind == "local":
        z[:, len(LOCAL) :] = 0
    return z


@dataclass(frozen=True)
class Model:
    kind: str
    values: dict

    def __post_init__(self):
        if self.kind == "platt":
            shapes = dict(coefficients=(2,))
        elif self.kind in ("local", "temporal"):
            n = len(FEATURES)
            shapes = dict(
                center=(n,),
                spread=(n,),
                w1=(n, WIDTH),
                b1=(WIDTH,),
                w2=(WIDTH, WIDTH),
                b2=(WIDTH,),
                w3=(WIDTH, 1),
                b3=(1,),
            )
        else:
            raise ValueError("unknown calibration")
        if (
            set(shapes) != set(self.values)
            or any(
                value.shape != shapes[key]
                or not np.isfinite(value).all()
                or np.max(np.abs(value)) > 1e4
                for key, value in self.values.items()
            )
            or ("spread" in shapes and np.min(self.values["spread"]) < 1e-5)
        ):
            raise ValueError("invalid calibration parameters")

    def predict(self, x):
        if x.ndim != 2 or x.shape[1] != len(FEATURES) or not np.isfinite(x).all():
            raise ValueError("invalid confidence inputs")
        p = self.values
        if self.kind == "platt":
            a, b = p["coefficients"]
            return sigmoid(a * x[:, 0] + b)
        z = normalized(self.kind, x, p)
        h = np.maximum(z @ p["w1"] + p["b1"], 0)
        h = np.maximum(h @ p["w2"] + p["b2"], 0)
        return sigmoid(x[:, 0] + (h @ p["w3"] + p["b3"])[:, 0])

    def export(self):
        return {k: v.tolist() for k, v in self.values.items()}


def scalar(x, y):
    """Newton updates for the two-parameter logistic calibration control."""
    z = np.column_stack((x[:, 0], np.ones(len(y))))
    coef = np.array([1.0, 0.0])
    for _ in range(32):
        p = sigmoid(z @ coef)
        h = (z.T * (p * (1 - p))) @ z + np.eye(2) * 1e-8
        delta = np.linalg.solve(h, z.T @ (p - y))
        coef -= delta / max(1.0, np.linalg.norm(delta) / 2)
        if np.linalg.norm(delta) < 1e-7:
            break
    return Model("platt", dict(coefficients=coef.astype(np.float32)))


def residual(kind, training, validation):
    import torch
    from torch import nn
    from ...train import normalize

    if kind not in ("local", "temporal"):
        raise ValueError("invalid residual mode")
    x, y = training
    a, b = validation
    p = normalize(x)
    torch.manual_seed(10703)
    rng = torch.Generator().manual_seed(10704)
    net = nn.Sequential(
        nn.Linear(len(FEATURES), WIDTH),
        nn.ReLU(),
        nn.Linear(WIDTH, WIDTH),
        nn.ReLU(),
        nn.Linear(WIDTH, 1),
    )
    with torch.no_grad():
        net[-1].weight.zero_()
        net[-1].bias.zero_()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, EPOCHS, eta_min=0.0003
    )
    train = torch.from_numpy(normalized(kind, x, p))
    dev = torch.from_numpy(normalized(kind, a, p))
    offset, base, labels = map(torch.from_numpy, (x[:, 0], a[:, 0], y))
    trace = []
    for _ in range(EPOCHS):
        for idx in torch.randperm(len(y), generator=rng).split(4096):
            optimizer.zero_grad(set_to_none=True)
            logits = offset[idx] + net(train[idx])[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels[idx])
            loss.backward()
            optimizer.step()
        schedule.step()
        with torch.no_grad():
            prob = torch.sigmoid(base + net(dev)[:, 0]).numpy()
            score = float(np.mean((prob - b) ** 2, dtype=float))
        if not np.isfinite(score):
            raise ValueError("nonfinite validation score")
        if not trace or score < min(trace):
            values = dict(p)
            for i, layer in enumerate(net[::2], 1):
                values[f"w{i}"] = layer.weight.detach().numpy().T.copy()
                values[f"b{i}"] = layer.bias.detach().numpy().copy()
            best = Model(kind, values)
            if not np.allclose(best.predict(a), prob, atol=5e-6):
                raise ValueError("calibration export mismatch")
        trace.append(score)
    return best, trace
