"""Global and per-pixel mixtures over explicitly available appearance proposals."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from ..filter import Estimate
from .bank import N, COLUMNS

WIDTH = 32
EPOCHS = 18
OUTPUTS = N + 2


def cues(data):
    x = data.copy()
    x[:, 1:N] -= data[:, :1]
    return x


def normalized(x, stats):
    return np.clip((x - stats["center"]) / stats["spread"], -6, 6)


@dataclass(frozen=True)
class Model:
    kind: str
    values: dict

    def __post_init__(self):
        n = len(COLUMNS)
        if self.kind == "global":
            expected = dict(logits=(OUTPUTS,))
        elif self.kind == "adaptive":
            expected = dict(
                center=(n,),
                spread=(n,),
                w1=(n, WIDTH),
                b1=(WIDTH,),
                w2=(WIDTH, WIDTH),
                b2=(WIDTH,),
                w3=(WIDTH, OUTPUTS),
                b3=(OUTPUTS,),
            )
        else:
            raise ValueError("unknown completion method")
        if (
            set(self.values) != set(expected)
            or any(
                a.shape != expected[k]
                or a.dtype != np.float32
                or not np.isfinite(a).all()
                or np.max(np.abs(a)) > 1e4
                for k, a in self.values.items()
            )
            or ("spread" in expected and np.min(self.values["spread"]) < 1e-5)
        ):
            raise ValueError("invalid completion parameters")

    def export(self):
        return {k: v.tolist() for k, v in self.values.items()}

    def predict(self, x):
        if (
            x.ndim != 2
            or x.shape[1] != len(COLUMNS)
            or x.dtype != np.float32
            or not np.isfinite(x).all()
            or not np.all(x[:, N] == 1)
        ):
            raise ValueError("invalid donor inputs")
        p = self.values
        if self.kind == "global":
            raw = np.broadcast_to(p["logits"], (len(x), OUTPUTS))
        else:
            z = normalized(cues(x), p)
            a = np.maximum(0, z @ p["w1"] + p["b1"])
            b = np.maximum(0, a @ p["w2"] + p["b2"])
            raw = b @ p["w3"] + p["b3"]
        logits = np.where(x[:, N : 2 * N] > 0, np.clip(raw[:, :N], -40, 40), -10000)
        weights = np.exp(logits - logits.max(axis=1, keepdims=True))
        weights /= weights.sum(axis=1, keepdims=True)
        mean = np.sum(weights * x[:, :N], axis=1) + 12 * np.tanh(raw[:, N])
        scale = np.exp(np.clip(2.5 + raw[:, N + 1], -0.7, 4.3))
        return Estimate(np.clip(mean, 0, 255), scale)


def fit(kind, training, validation):
    import torch
    from torch import nn
    from ..train import normalize

    torch.manual_seed(8017)
    rng = torch.Generator().manual_seed(8018)
    x, y = training
    a, b = validation
    if kind == "adaptive":
        stats = normalize(cues(x))
        net = nn.Sequential(
            nn.Linear(len(COLUMNS), WIDTH),
            nn.ReLU(),
            nn.Linear(WIDTH, WIDTH),
            nn.ReLU(),
            nn.Linear(WIDTH, OUTPUTS),
        )
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=1e-4)
        center = torch.from_numpy(stats["center"])
        spread = torch.from_numpy(stats["spread"])

        def parameters(rows):
            z = rows.clone()
            z[:, 1:N] -= rows[:, :1]
            return net(((z - center) / spread).clamp(-6, 6))

        def export():
            values = dict(stats)
            for j, layer in enumerate(net[::2], 1):
                values[f"w{j}"] = layer.weight.detach().numpy().T.copy()
                values[f"b{j}"] = layer.bias.detach().numpy().copy()
            return Model(kind, values)
    elif kind == "global":
        constant = nn.Parameter(torch.zeros(OUTPUTS))
        optimizer = torch.optim.AdamW([constant], lr=0.02, weight_decay=1e-4)

        def parameters(rows):
            return constant.expand(len(rows), -1)

        def export():
            return Model(kind, dict(logits=constant.detach().numpy().copy()))
    else:
        raise ValueError("unknown mixture")

    def forward(rows):
        values = parameters(rows)
        logits = (
            values[:, :N].clamp(-40, 40).masked_fill(rows[:, N : 2 * N] <= 0, -10000)
        )
        probs = torch.softmax(logits, dim=1)
        mean = (probs * rows[:, :N]).sum(1) + 12 * torch.tanh(values[:, N])
        return mean.clamp(0, 255), (2.5 + values[:, N + 1]).clamp(-0.7, 4.3)

    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, EPOCHS, eta_min=0.0003
    )
    X, Y, A = map(torch.from_numpy, (x, y, a))
    trace = []
    for _ in range(EPOCHS):
        for idx in torch.randperm(len(x), generator=rng).split(4096):
            optimizer.zero_grad(set_to_none=True)
            mean, log_scale = forward(X[idx])
            delta = torch.sqrt((mean - Y[idx]) ** 2 + 0.25)
            loss = (
                delta / 10 + 0.12 * (delta.detach() * torch.exp(-log_scale) + log_scale)
            ).mean()
            loss.backward()
            optimizer.step()
        schedule.step()
        with torch.no_grad():
            value, s = forward(A)
            score = float(np.mean(np.abs(value.numpy() - b), dtype=float))
        if not np.isfinite(score):
            raise ValueError("nonfinite completion loss")
        if not trace or score < min(trace):
            best = export()
            test = best.predict(a)
            if not np.allclose(
                value.numpy(), test.intensity, atol=1e-3
            ) or not np.allclose(s.exp().numpy(), test.scale, atol=1e-3):
                raise ValueError("completion export mismatch")
        trace.append(score)
    return best, trace
