"""Fit the small selector. Only the training and tuning archives are opened."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import io
from pathlib import Path
import numpy as np
import torch
from torch import nn

from rover_replay.records import canonical, digest, natural, seal
from rover_dynamics.observations import DT
from rover_dynamics.motion import integrate
from response_study.evaluate import measure
from . import features, cache, predict

SEED = 412031


@dataclass(frozen=True)
class Settings:
    seed: int = SEED
    epochs: int = 48
    batch: int = 256
    learning_rate: float = 0.004
    regularization: float = 0.002

    def __post_init__(self):
        natural(self.seed, 0, 2**31 - 1)
        natural(self.epochs, 1, 256)
        natural(self.batch, 8, 4096)
        if not (
            0.00001 <= self.learning_rate <= 0.1 and 0 <= self.regularization <= 0.2
        ):
            raise ValueError("selector training")


class Constant(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(n))

    def forward(self, x):
        return self.bias.expand(len(x), -1)


class Network(nn.Module):
    def __init__(self, arch):
        super().__init__()
        self.arch = arch
        n = features.WIDTH
        if arch.width > 0:
            self.first = nn.Linear(n, arch.width)
            self.second = nn.Linear(arch.width, arch.width)
            n = arch.width
        self.output = nn.Linear(n, arch.output) if arch.width else Constant(arch.output)

    def forward(self, x):
        if self.arch.width > 0:
            x = nn.functional.silu(self.first(x))
            x = nn.functional.silu(self.second(x))
        y = self.output(x).reshape(len(x), len(self.arch.names), self.arch.channels)
        return y.softmax(dim=1).expand(-1, -1, 3)


def path(votes, weights):
    field = (votes * weights[:, :, None, :]).sum(1)
    vx, vy, w = field.unbind(2)
    d = w * DT
    yaw = d.cumsum(1)
    gain = DT * torch.sinc(d / (2 * torch.pi))
    theta = yaw - 0.5 * d
    c, s = gain * torch.cos(theta), gain * torch.sin(theta)
    return torch.stack(
        ((c * vx - s * vy).cumsum(1), (s * vx + c * vy).cumsum(1), yaw), dim=2
    )


def costs(path, truth):
    d = path - truth
    xy = torch.linalg.vector_norm(d[:, :, :2], dim=2)
    yaw = torch.atan2(torch.sin(d[:, :, 2]), torch.cos(d[:, :, 2])).abs()
    err = xy + 0.4 * yaw
    return err[:, 19], err[:, :20].mean(1), err[:, -1]


def objective(path, truth):
    final, trace, end = costs(path, truth)
    return 1000.0 * (final + 0.15 * trace + 0.1 * end).mean()


def tensors(b, arch, mean, scale):
    return tuple(
        torch.from_numpy(np.ascontiguousarray(x, dtype="f4"))
        for x in (
            features.standardize(b.x, mean, scale),
            b.forecasts[:, arch.select],
            b.actual,
        )
    )


def export(model, mean, scale):
    buf = io.BytesIO()
    np.savez(
        buf,
        mean=mean,
        scale=scale,
        **{k: v.detach().numpy() for k, v in model.state_dict().items()},
    )
    return buf.getvalue()


def fit(train, tune, kind, settings, *, progress=None):
    arch = predict.VARIANTS[kind]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(settings.seed)
    rng = np.random.default_rng(settings.seed)
    mean = train.x.mean(axis=0, dtype=float).astype("f4")
    scale = train.x.std(axis=0, dtype=float).clip(0.0001).astype("f4")
    x, u, y = tensors(train, arch, mean, scale)
    dx, du, dy = tensors(tune, arch, mean, scale)
    net = Network(arch)
    optim = torch.optim.AdamW(
        net.parameters(),
        lr=settings.learning_rate if arch.width else 0.05,
        weight_decay=settings.regularization,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, settings.epochs, eta_min=0.0001
    )
    best = np.inf
    curve = []
    winner = None
    for epoch in range(1, settings.epochs + 1):
        net.train()
        order = rng.permutation(len(x))
        total = 0.0
        for i in range(0, len(x), settings.batch):
            ids = order[i : i + settings.batch]
            optim.zero_grad(set_to_none=True)
            weight = net(x[ids])
            loss = objective(path(u[ids], weight), y[ids])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
            optim.step()
            total += loss.item() * len(ids)
        schedule.step()
        net.eval()
        with torch.no_grad():
            predicted = path(du, net(dx))
            error, _, _ = costs(predicted, dy)
            primary = float(error.double().mean())
            if not np.isfinite(primary):
                raise ValueError("unstable selector")
            entry = dict(epoch=epoch, fit_mm=total / len(x), tune_m=primary)
            if primary < best:
                winner = entry
                best = primary
                blob = export(net, mean, scale)
            curve.append(entry)
            if progress and (epoch == 1 or epoch % 8 == 0 or epoch == settings.epochs):
                progress(f"{kind} {epoch} tune {1000.0 * primary:.3f} mm")
    gate = predict.unpack(blob, kind)
    votes = predict.combine(tune.forecasts[:, arch.select], gate.probabilities(tune.x))
    actual = measure(integrate(votes), tune.actual)["objective_m"].mean()
    if abs(best - actual) > 1.0e-6:
        raise ValueError("portable and fitted selectors disagree")
    return blob, b"".join(canonical(v) + b"\n" for v in curve), winner


def publish(train, tune, out, kind, settings, *, verify=False, progress=None):
    if (
        train.recipe["split"] != "train"
        or tune.recipe["split"] != "tune"
        or train.recipe["models"] != tune.recipe["models"]
        or {a.recipe["fault"] for a in (train, tune)} != {"clean"}
        or train.recipe["seed"] == tune.recipe["seed"]
        or train.identity == tune.identity
    ):
        raise ValueError("wrong selector inputs")
    blob, curve, selected = fit(
        train.merged(), tune.merged(), kind, settings, progress=progress
    )
    record = dict(
        format="motion-selector-1",
        scope="synthetic",
        kind=kind,
        config=asdict(settings),
        data=dict(train=train.identity, tune=tune.identity),
        models=train.recipe["models"],
        training=digest(Path(__file__).read_bytes()),
        predictor=digest(Path(predict.__file__).read_bytes()),
        dependencies=cache.code(),
        selected=selected,
        curve=digest(curve),
        sha256=digest(blob),
        torch=str(torch.__version__),
        numpy=np.__version__,
    )
    meta = canonical(record) + b"\n"
    for name, content in (
        ("parameters.npz", blob),
        ("epochs.jsonl", curve),
        ("model.json", meta),
    ):
        p = out / kind / name
        if verify:
            if p.read_bytes() != content:
                raise ValueError("different selector " + name)
        else:
            seal(p, content)
    return digest(meta)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("kinds", nargs="+", choices=predict.VARIANTS)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--epochs", type=int, default=Settings.epochs)
    p.add_argument("--seed", type=int, default=Settings.seed)
    a = p.parse_args()
    train = cache.read(a.source, "train")
    tune = cache.read(a.source, "tune")
    for kind in a.kinds:
        print(
            kind,
            publish(
                train,
                tune,
                a.out,
                kind,
                Settings(seed=a.seed, epochs=a.epochs),
                verify=a.verify,
                progress=lambda x: print(x, flush=True),
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
