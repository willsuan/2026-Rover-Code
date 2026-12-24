"""Fit a two-state progress correction and a horizon-wise error model."""

from __future__ import annotations
import argparse
from dataclasses import dataclass, asdict
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as op
from wheel_localization.model import numeric
from rover_dynamics.motion import integrate
from rover_replay.records import digest, canonical, seal
from . import features as F, model as M, data as D


@dataclass(frozen=True)
class Recipe:
    seed: int
    epochs: int = 28
    lr: float = 0.003
    batch: int = 256
    scale_weight: float = 0.045


def scan(start, level, keep):
    """Inclusive scan of scalar affine transitions, preserving prefix order."""
    alpha = keep
    beta = (1.0 - keep) * level
    stride = 1
    while stride < keep.shape[1]:
        beta = torch.cat(
            (
                beta[:, :stride],
                beta[:, stride:] + alpha[:, stride:] * beta[:, :-stride],
            ),
            1,
        )
        alpha = torch.cat(
            (alpha[:, :stride], alpha[:, stride:] * alpha[:, :-stride]), 1
        )
        stride *= 2
    return alpha * start + beta


class Net(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in F.TYPES:
            raise ValueError("unknown progress architecture")
        self.kind = kind
        w = F.HIDDEN
        self.past = nn.GRU(F.WIDTH, w, batch_first=True)
        self.start = nn.Linear(w, 1)
        self.history = nn.Linear(w, w)
        self.offer = nn.Linear(F.PLAN, w)
        self.output = nn.Linear(w, 3)
        with torch.no_grad():
            self.start.bias.fill_(-2.6)
            self.output.bias.copy_(torch.tensor([-2.6, 1.7, -1.5]))

    def forward(self, x, q):
        h = self.past(x)[1][0]
        value = self.output(op.silu(self.history(h)[:, None] + self.offer(q)))
        target, retention, logits = value.unbind(-1)
        p = target.sigmoid()
        if self.kind != "direct":
            p = scan(self.start(h).sigmoid(), p, retention.sigmoid())
        time = 0.1 * torch.arange(1, q.shape[1] + 1, dtype=q.dtype, device=q.device)
        scale = 0.002 + time[None] * (0.003 + 0.2 * op.softplus(logits))
        return p, scale

    def export(self):
        return M.Model(
            self.kind,
            {k: v.detach().cpu().numpy().copy() for k, v in self.state_dict().items()},
        )


def encode(rows, kind, device):
    # Positive unit forward contributions use the same headings as the base.
    # Only predicted longitudinal velocity is attenuated by the new model.
    base = rows.baseline.astype(float)
    rel = integrate(base)[..., :2] - rows.target[..., :2]
    component = base.copy()
    component[..., 0] = np.maximum(component[..., 0], 0.0)
    component[..., 1] = 0.0
    correction = np.diff(
        integrate(component)[..., :2], axis=1, prepend=np.zeros_like(rel[:, :1])
    )
    offers = np.concatenate(
        [F.proposals(d.past, d.proposal, d.baseline) for d in rows.windows(2048)], 0
    )
    return tuple(
        torch.from_numpy(v.astype("f4", copy=False)).to(device)
        for v in (F.masked(rows.past, kind), offers, rel, correction)
    )


def score(net, batch):
    x, q, raw, correction = batch
    amount, scale = net(x, q)
    difference = raw - torch.cumsum(amount[..., None] * correction, dim=1)
    error = torch.linalg.vector_norm(difference, dim=-1)
    return amount, scale, error


def objective(scale, error, weight):
    # A position objective and a proper conditional mean absolute error loss.
    # Disjoint gradient through error prevents shrinking error for the scale task.
    end = error[:, -1].mean()
    distance = end + 0.6 * error.mean()
    calibration = (scale.log() + error.detach() / scale).mean()
    return 10.0 * distance + weight * calibration


@torch.no_grad()
def evaluate(net, batch):
    outputs = [
        score(net, tuple(x[i : i + 512] for x in batch))
        for i in range(0, len(batch[0]), 512)
    ]
    return tuple(
        torch.cat(items, 0).cpu().numpy() for items in zip(*outputs, strict=True)
    )


def compare(net, rows, reference):
    gains = []
    scales = []
    errors = []
    for r in rows.windows():
        p = net.condition(r.past).apply(r.proposal, r.baseline)
        gains.append(p.attenuation)
        scales.append(p.scale)
        errors.append(np.linalg.norm(p.path[..., :2] - r.target[..., :2], axis=-1))
    diff = {}
    for k, g, v in zip(
        ("attenuation", "scale", "error"),
        (gains, scales, errors),
        reference,
        strict=True,
    ):
        b = np.concatenate(g, 0)
        if not np.allclose(b, v, atol=2e-5, rtol=1e-5):
            raise ValueError(f"different portable prediction for {k}")
        diff[k] = float(np.max(abs(b - v)))
    return diff


def learn(data, kind, cfg, *, device="cpu"):
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    net = Net(kind).to(device)
    training = encode(data.train, kind, device)
    validation = encode(data.dev, kind, device)
    solver = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=0.003)
    steps = torch.optim.lr_scheduler.CosineAnnealingLR(
        solver, cfg.epochs, eta_min=cfg.lr * 0.05
    )
    start = perf_counter()
    best = np.inf
    log = []
    for epoch in range(1, cfg.epochs + 1):
        order = rng.permutation(len(data.train))
        total = 0.0
        for i in range(0, len(order), cfg.batch):
            index = torch.from_numpy(order[i : i + cfg.batch]).to(device)
            batch = tuple(t[index] for t in training)
            solver.zero_grad(set_to_none=True)
            _, scale, error = score(net, batch)
            loss = objective(scale, error, cfg.scale_weight)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
            solver.step()
            total += loss.item() * len(index)
        steps.step()
        prediction = evaluate(net, validation)
        row = dict(
            epoch=epoch, training=total / len(order), **data.metric(prediction[2])
        )
        log.append(row)
        if row["metric"] < best:
            best = row["metric"]
            model = net.export()
            reference = prediction
        if epoch % 2 == 0 or epoch == 1:
            print(
                kind,
                cfg.seed,
                epoch,
                round(row["metric"], 6),
                round(perf_counter() - start, 1),
                flush=True,
            )
    parity = compare(model, data.dev, reference)
    return model, log, parity


def code():
    return {
        **D.A.code(),
        "model": digest(Path(M.__file__).read_bytes()),
        "data": digest(Path(D.__file__).read_bytes()),
        "train": digest(Path(__file__).read_bytes()),
    }


def fit(data, out, kind, seed, *, pilot=False, verify=False, device="cpu"):
    cfg = Recipe(seed, epochs=3, batch=64) if pilot else Recipe(seed)
    model, log, parity = learn(data, kind, cfg, device=device)
    weights = numeric(model.weights)
    curve = canonical(log) + b"\n"
    doc = dict(
        format="progress-model-1",
        scope="synthetic",
        pilot=pilot,
        kind=kind,
        inputs=data.keys,
        code=code(),
        training_queries=len(data.train),
        development_queries=len(data.dev),
        recipe=asdict(cfg),
        comparison=parity,
        best=min(log, key=lambda k: k["metric"]),
        device=device,
        numpy=np.__version__,
        torch=str(torch.__version__),
        weights=digest(weights),
        history=digest(curve),
    )
    for k, raw in (
        ("weights.npz", weights),
        ("epochs.json", curve),
        ("model.json", canonical(doc) + b"\n"),
    ):
        path = out / kind / str(seed) / k
        if verify:
            if path.read_bytes() != raw:
                raise ValueError("changed training output")
        else:
            seal(path, raw)
    return M.Model.load(out, kind, seed, pilot=pilot, keys=data.keys).key


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("kinds", nargs="+", choices=F.TYPES)
    p.add_argument("--seeds", nargs="+", type=int, choices=F.SEEDS, default=F.SEEDS)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(a.device == "cpu")
    d = D.training(a.inputs, pilot=a.pilot)
    for k in a.kinds:
        for seed in a.seeds:
            print(
                k,
                seed,
                fit(
                    d,
                    a.models,
                    k,
                    seed,
                    pilot=a.pilot,
                    verify=a.verify,
                    device=a.device,
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
