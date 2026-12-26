"""An adaptive and a global mixture over identical disparity hypotheses."""

from dataclasses import dataclass

import numpy as np

from . import CANDIDATES, CONTEXT

N = len(CANDIDATES)
D = N + len(CONTEXT)
WIDTH = 48
EPOCHS = 24


def cues(x):
    values = x.copy()
    values[:, 1:N] = np.clip(x[:, 1:N] - x[:, :1], -30, 30)
    return values


@dataclass(frozen=True)
class Model:
    kind: str
    parameters: dict

    def __post_init__(self):
        if self.kind == "global":
            expected = dict(const=(N + 1,))
        elif self.kind == "learned":
            expected = dict(
                center=(D,),
                spread=(D,),
                w1=(D, WIDTH),
                b1=(WIDTH,),
                w2=(WIDTH, WIDTH),
                b2=(WIDTH,),
                w3=(WIDTH, N + 1),
                b3=(N + 1,),
            )
        else:
            raise ValueError("unknown depth mixture")
        values = self.parameters
        if (
            set(values) != set(expected)
            or any(
                v.shape != expected[k]
                or v.dtype != np.float32
                or not np.isfinite(v).all()
                or np.max(np.abs(v)) > 1e4
                for k, v in values.items()
            )
            or ("spread" in values and values["spread"].min() < 1e-5)
        ):
            raise ValueError("invalid depth mixture parameters")

    def export(self):
        return {name: value.tolist() for name, value in self.parameters.items()}

    def predict(self, data):
        if (
            data.ndim != 2
            or data.shape[1] != D
            or data.dtype != np.float32
            or not np.isfinite(data).all()
            or np.any(data[:, :N] <= 0)
        ):
            raise ValueError("invalid disparity proposals")
        p = self.parameters

        def batch(x):
            if self.kind == "global":
                y = np.broadcast_to(p["const"], (len(x), N + 1))
            else:
                z = np.clip((cues(x) - p["center"]) / p["spread"], -6, 6)
                a = np.maximum(0, z @ p["w1"] + p["b1"])
                b = np.maximum(0, a @ p["w2"] + p["b2"])
                y = b @ p["w3"] + p["b3"]
            logits = y[:, :N]
            weights = np.exp(logits - logits.max(axis=1, keepdims=True))
            weights /= weights.sum(axis=1, keepdims=True)
            d = (weights * x[:, :N]).sum(axis=1)
            return np.maximum(0.1, d + 2 * np.tanh(y[:, N]))

        if not len(data):
            return np.empty(0, np.float32)
        return np.concatenate(
            [batch(data[k : k + 32768]) for k in range(0, len(data), 32768)]
        )


def fit(kind, training, validation):
    import torch
    from torch import nn
    from ...train import normalize

    x, y = training
    a, b = validation
    torch.manual_seed(921)
    rng = torch.Generator().manual_seed(922)
    if kind == "learned":
        stats = normalize(cues(x))
        net = nn.Sequential(
            nn.Linear(D, WIDTH),
            nn.ReLU(),
            nn.Linear(WIDTH, WIDTH),
            nn.ReLU(),
            nn.Linear(WIDTH, N + 1),
        )
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=1e-4)

        def inputs(data):
            return torch.from_numpy(
                np.clip((cues(data) - stats["center"]) / stats["spread"], -6, 6)
            )

        def export():
            params = dict(stats)
            for k, layer in enumerate(net[::2], 1):
                params[f"w{k}"] = layer.weight.detach().numpy().T.copy()
                params[f"b{k}"] = layer.bias.detach().numpy().copy()
            return Model(kind, params)
    elif kind == "global":
        constant = nn.Parameter(torch.zeros(N + 1))
        optimizer = torch.optim.AdamW([constant], lr=0.025, weight_decay=1e-4)

        def inputs(data):
            return torch.empty((len(data), 0))

        def net(data):
            return constant.expand(len(data), N + 1)

        def export():
            return Model(kind, dict(const=constant.detach().numpy().copy()))
    else:
        raise ValueError("unknown depth mixture")

    def estimate(values, data):
        raw = net(values)
        weights = torch.softmax(raw[:, :N], dim=1)
        return ((weights * data).sum(dim=1) + 2 * torch.tanh(raw[:, N])).clamp_min(0.1)

    X, Y = inputs(x), torch.from_numpy(y)
    A = inputs(a)
    samples, valid = torch.from_numpy(x[:, :N]), torch.from_numpy(a[:, :N])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, EPOCHS, eta_min=0.0003
    )
    losses = []
    for _ in range(EPOCHS):
        for ids in torch.randperm(len(x), generator=rng).split(2048):
            optimizer.zero_grad(set_to_none=True)
            error = estimate(X[ids], samples[ids]) - Y[ids]
            loss = (
                0.4 * torch.sqrt(error**2 + 0.01) + 0.6 * torch.log1p(error**2)
            ).mean()
            loss.backward()
            optimizer.step()
        schedule.step()
        with torch.no_grad():
            prediction = estimate(A, valid).numpy()
        score = float(np.mean(np.abs(prediction - b), dtype=float))
        if not np.isfinite(score):
            raise ValueError("nonfinite disparity loss")
        if not losses or score < min(losses):
            selected = export()
            if not np.allclose(selected.predict(a), prediction, atol=0.0005, rtol=1e-5):
                raise ValueError("depth export mismatch")
        losses.append(score)
    return selected, losses
