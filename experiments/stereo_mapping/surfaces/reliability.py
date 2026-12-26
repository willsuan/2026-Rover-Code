"""Infer the probability of a correct nearest-surface hit from one disk's evidence."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import FEATURES


WIDTH = 24
EPOCHS = 18
KINDS = ("logistic", "nonlinear")


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


@dataclass(frozen=True)
class Model:
    kind: str
    parameters: dict

    def __post_init__(self):
        n = len(FEATURES)
        shapes = dict(center=(n,), spread=(n,))
        if self.kind == "logistic":
            shapes.update(coef=(n + 1,))
        elif self.kind == "nonlinear":
            shapes.update(
                w1=(n, WIDTH),
                b1=(WIDTH,),
                w2=(WIDTH, WIDTH),
                b2=(WIDTH,),
                w3=(WIDTH, 1),
                b3=(1,),
            )
        else:
            raise ValueError("unknown surface model")
        if (
            set(shapes) != set(self.parameters)
            or any(
                a.shape != shapes[k]
                or not np.isfinite(a).all()
                or np.max(np.abs(a)) > 1e5
                for k, a in self.parameters.items()
            )
            or np.min(self.parameters["spread"]) < 1e-5
        ):
            raise ValueError("invalid surface parameters")

    def predict(self, x):
        if x.ndim != 2 or x.shape[1] != len(FEATURES) or not np.isfinite(x).all():
            raise ValueError("invalid surface features")
        p = self.parameters

        def evaluate(chunk):
            z = standardize(chunk, p)
            if self.kind == "logistic":
                return sigmoid(z @ p["coef"][:-1] + p["coef"][-1])
            h = np.maximum(z @ p["w1"] + p["b1"], 0)
            h = np.maximum(h @ p["w2"] + p["b2"], 0)
            return sigmoid((h @ p["w3"] + p["b3"])[:, 0])

        return np.concatenate(
            [evaluate(x[i : i + 65536]) for i in range(0, len(x), 65536)]
        )

    def export(self):
        return {key: value.tolist() for key, value in self.parameters.items()}


def standardize(x, p):
    return np.clip((x - p["center"]) / p["spread"], -6, 6)


def linear(x, y, stats):
    """Ridge-regularized logistic regression with damped Newton steps."""
    z = np.column_stack((standardize(x, stats), np.ones(len(x))))
    ridge = np.eye(z.shape[1]) * 1e-4 * len(x)
    ridge[-1, -1] = 0
    coef = np.zeros(z.shape[1])
    for _ in range(24):
        p = sigmoid(z @ coef)
        gradient = z.T @ (p - y) + ridge @ coef
        hessian = (z.T * (p * (1 - p))) @ z + ridge
        step = np.linalg.solve(hessian, gradient)
        coef -= step / max(1.0, np.linalg.norm(step) / 4)
        if np.linalg.norm(step) < 1e-6:
            break
    return Model("logistic", dict(**stats, coef=coef.astype(np.float32)))


def fit(train, validation):
    import torch
    from torch import nn

    x, y = train
    a, b = validation
    stats = dict(
        center=x.mean(axis=0, dtype=float).astype(np.float32),
        spread=x.std(axis=0, dtype=float).clip(min=0.01).astype(np.float32),
    )
    logistic = linear(x, y, stats)

    def brier(model):
        return float(np.mean((model.predict(a) - b) ** 2, dtype=float))

    torch.manual_seed(8021)
    rng = torch.Generator().manual_seed(8022)
    net = nn.Sequential(
        nn.Linear(len(FEATURES), WIDTH),
        nn.ReLU(),
        nn.Linear(WIDTH, WIDTH),
        nn.ReLU(),
        nn.Linear(WIDTH, 1),
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, EPOCHS, eta_min=0.0003
    )
    inp, target = torch.from_numpy(standardize(x, stats)), torch.from_numpy(y)
    valid = torch.from_numpy(standardize(a, stats))
    history = []
    for _ in range(EPOCHS):
        for idx in torch.randperm(len(y), generator=rng).split(4096):
            optimizer.zero_grad(set_to_none=True)
            logits = net(inp[idx])[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(logits, target[idx])
            loss.backward()
            optimizer.step()
        schedule.step()
        with torch.no_grad():
            prob = torch.sigmoid(net(valid)[:, 0]).numpy()
            score = float(np.mean((prob - b) ** 2, dtype=float))
        if not np.isfinite(score):
            raise ValueError("nonfinite reliability loss")
        if not history or score < min(history):
            p = dict(stats)
            for i, layer in enumerate(net[::2], 1):
                p["w" + str(i)] = layer.weight.detach().numpy().T.copy()
                p["b" + str(i)] = layer.bias.detach().numpy().copy()
            best = Model("nonlinear", p)
            if not np.allclose(best.predict(a), prob, atol=5e-6):
                raise ValueError("surface export mismatch")
        history.append(score)
    losses = dict(logistic=[brier(logistic)], nonlinear=history)
    return dict(logistic=logistic, nonlinear=best), losses


def selected(losses):
    if (
        set(losses) != set(KINDS)
        or len(losses["logistic"]) != 1
        or len(losses["nonlinear"]) != EPOCHS
    ):
        raise ValueError("invalid surface selection")
    return min(KINDS, key=lambda name: min(losses[name]))
