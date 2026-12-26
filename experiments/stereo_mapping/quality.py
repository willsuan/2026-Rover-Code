"""Synthetic supervision for depth reliability, distinct from image error."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from . import rays, render


WIDTH = 24
CUTOFF = 0.95
D = rays.INPUT.index("disparity")
SHAPES = {
    "center": (len(rays.INPUT),),
    "spread": (len(rays.INPUT),),
    "w1": (len(rays.INPUT), WIDTH),
    "b1": (WIDTH,),
    "w2": (WIDTH, WIDTH),
    "b2": (WIDTH,),
    "w3": (WIDTH, 2),
    "b3": (2,),
}


def good(prediction, reference):
    """At most one pixel and at most 10% relative axial depth error."""
    error = np.abs(reference - prediction)
    return (
        (reference > 0) & (prediction > 0) & (error <= 1) & (error <= 0.1 * prediction)
    )


@dataclass(frozen=True)
class Estimate:
    probability: np.ndarray
    disparity: np.ndarray


@dataclass(frozen=True)
class Model:
    weights: dict

    def __post_init__(self):
        if (
            set(self.weights) != set(SHAPES)
            or any(
                a.shape != SHAPES[k]
                or a.dtype != np.float32
                or not np.isfinite(a).all()
                or np.any(np.abs(a) > 1e4)
                for k, a in self.weights.items()
            )
            or np.any(self.weights["spread"] < 1e-5)
        ):
            raise ValueError("invalid geometry parameters")

    @classmethod
    def load(cls, info):
        if info.get("domain") != "quarry" or info.get("columns") != list(rays.INPUT):
            raise ValueError("expected procedural supervision")
        return cls({k: np.asarray(v, np.float32) for k, v in info["geometry"].items()})

    def export(self):
        return {k: v.tolist() for k, v in self.weights.items()}

    def predict(self, x):
        if (
            x.ndim != 2
            or x.shape[1] != len(rays.INPUT)
            or x.dtype != np.float32
            or not np.isfinite(x).all()
            or np.any(x[:, D] <= 0)
        ):
            raise ValueError("invalid geometry features")
        p = self.weights
        z = np.clip((x - p["center"]) / p["spread"], -6, 6)
        h = np.maximum(z @ p["w1"] + p["b1"], 0)
        h = np.maximum(h @ p["w2"] + p["b2"], 0)
        values = h @ p["w3"] + p["b3"]
        probability = 1 / (1 + np.exp(-np.clip(values[:, 0], -30, 30)))
        correction = 0.75 * np.tanh(values[:, 1])
        return Estimate(probability, np.maximum(0.1, x[:, D] + correction))

    def image(self, previous, left, step):
        observed = rays.describe(
            previous, left, step.right_prior, step.pose.current_from_previous
        )
        est = self.predict(observed.data)
        zero = np.zeros_like(left)
        return Estimate(
            render.image_like(zero, observed.indices, est.probability),
            render.image_like(zero, observed.indices, est.disparity),
        )


def fit(training, validation):
    """Train against simulated depth labels. No reference is an inference input."""
    import torch
    from torch import nn
    from . import train

    torch.manual_seed(train.SEED)
    rng = torch.Generator().manual_seed(train.SEED + 1)
    statistics = train.normalize(training[0])

    def inputs(x, truth):
        z = np.clip((x - statistics["center"]) / statistics["spread"], -6, 6)
        target = np.column_stack((good(x[:, D], truth), truth - x[:, D], truth > 0))
        return torch.from_numpy(z), torch.from_numpy(target)

    def loss(net, x, target):
        logit, delta = net(x).unbind(1)
        risk = nn.functional.binary_cross_entropy_with_logits(logit, target[:, 0])
        residual = 0.75 * torch.tanh(delta) - target[:, 1].clamp(-0.75, 0.75)
        mask = target[:, 2]
        distance = (torch.sqrt(residual**2 + 0.01**2) * mask).sum() / mask.sum().clamp(
            min=1
        )
        return risk + distance

    net = nn.Sequential(
        nn.Linear(len(rays.INPUT), WIDTH),
        nn.ReLU(),
        nn.Linear(WIDTH, WIDTH),
        nn.ReLU(),
        nn.Linear(WIDTH, 2),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=train.RATE, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, train.EPOCHS, eta_min=0.0003
    )
    X, Y = inputs(*training)
    A, B = inputs(*validation)
    history = []
    for _ in range(train.EPOCHS):
        for idx in torch.randperm(len(X), generator=rng).split(train.BATCH):
            opt.zero_grad(set_to_none=True)
            loss(net, X[idx], Y[idx]).backward()
            opt.step()
        schedule.step()
        with torch.no_grad():
            value = float(loss(net, A, B))
        if not np.isfinite(value):
            raise ValueError("nonfinite geometry loss")
        if not history or value < min(history):
            params = dict(statistics)
            for i, layer in enumerate(net[::2], 1):
                params[f"w{i}"] = layer.weight.detach().numpy().T.copy()
                params[f"b{i}"] = layer.bias.detach().numpy().copy()
            best = Model(params)
            with torch.no_grad():
                logit, raw = net(A).unbind(1)
                score = torch.sigmoid(logit).numpy()
                correction = (0.75 * torch.tanh(raw)).numpy()
            out = best.predict(validation[0])
            if not np.allclose(out.probability, score, atol=5e-6) or not np.allclose(
                out.disparity,
                np.maximum(0.1, validation[0][:, D] + correction),
                atol=5e-6,
            ):
                raise ValueError("geometry export mismatch")
        history.append(value)
    return best, history
