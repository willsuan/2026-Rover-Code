"""Fit residual velocity and an auxiliary magnitude of local prediction error."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn

from rover_dynamics.episodes import MATCHED
from rover_replay.records import canonical, digest, seal
from . import tapes as T, features as F, signals as S, model as M


@dataclass(frozen=True)
class Recipe:
    seed: int = 944213
    epochs: int = 32
    batch: int = 256
    lr: float = 0.0025


def datasets(primary, extra, kind):
    base = T.read(primary, "fit", T.ORIGINAL, 32768)
    normal = T.read(primary, "dev", T.ORIGINAL, 2048)
    supplements = [T.read(extra, k, T.EXTRA, 2048) for k in MATCHED]
    fit = (
        base
        if kind == "temporal"
        else T.Tape.join([base] + [q.take(slice(1792)) for q in supplements])
    )
    dev = T.Tape.join([q.take(slice(1792, None)) for q in supplements])
    sources = dict(
        fit=base.key,
        dev=normal.key,
        extra=[k.key for k in supplements],
        additional_fit=0 if kind == "temporal" else 1792,
    )
    return fit, (normal, dev), sources


class Observer(nn.Module):
    def __init__(self, kind):
        super().__init__()
        h = F.HIDDEN
        self.embed = nn.Linear(F.WIDTH, h)
        self.read = nn.Linear(h, 3)
        self.lags = () if kind == "point" else F.DILATIONS
        self.local = nn.ModuleList(nn.Linear(h, h) for _ in self.lags)
        self.past = nn.ModuleList(nn.Linear(h, h, bias=False) for _ in self.lags)
        self.register_buffer("sign", torch.tensor([1.0, -1.0, 1.0]), persistent=False)

    def forward(self, values, anchor):
        h = fn.silu(self.embed(values))
        for lag, base, memory in zip(self.lags, self.local, self.past):
            y = base(h)
            if lag < h.shape[1]:
                y = y + fn.pad(memory(h[:, :-lag]), (0, 0, lag, 0))
            h = h + 0.65 * fn.silu(y)
        a, b = self.read(h).chunk(2, dim=0)
        pair = 0.5 * (a + b * self.sign)
        velocity = 0.2 * pair[..., :2] + torch.stack(
            (anchor, torch.zeros_like(anchor)), dim=2
        )
        return velocity, (pair[..., 2] - 4.0).clamp(-7.0, 0.5)

    def arrays(self):
        return {
            k: v.detach().cpu().numpy().copy() for k, v in self.state_dict().items()
        }


@dataclass
class Example:
    pair: torch.Tensor
    anchor: torch.Tensor
    local: torch.Tensor
    truth: torch.Tensor
    c: torch.Tensor
    s: torch.Tensor

    @classmethod
    def pack(cls, tape, mode, device):
        x = S.Evidence.select(tape.raw, mode)
        b = F.prepare(x)
        angle = (np.cumsum(x.omega, 1) - 0.5 * x.omega) * S.DT

        def tensor(v):
            return torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)).to(
                device
            )

        return cls(
            tensor(np.concatenate((b.original, b.reflected))),
            tensor(b.anchor),
            tensor(S.velocity(tape.truth)),
            tensor(tape.truth[..., :2]),
            tensor(np.cos(angle)),
            tensor(np.sin(angle)),
        )

    def errors(self, model):
        velocity, logs = model(self.pair, self.anchor)
        x, y = velocity.unbind(2)
        increments = (
            torch.stack((self.c * x - self.s * y, self.s * x + self.c * y), dim=2)
            * S.DT
        )
        residual = increments.cumsum(1) - self.truth
        dist = torch.sqrt(residual.square().sum(2) + 1.0e-9)
        local = torch.linalg.vector_norm(velocity - self.local, dim=2)
        return dist, local, logs

    def loss(self, model):
        pos, v, log_b = self.errors(model)
        # The auxiliary target is detached. Give the head no incentive to
        # increase absolute errors for a more predictable training label.
        scale = v.detach() * torch.exp(-log_b) + log_b
        return (
            v.mean()
            + 0.55 * pos.mean()
            + 0.40 * pos[:, -1].mean()
            + 0.0015 * scale.mean()
        )


def validation(samples, batch, device):
    return [
        [
            (Example.pack(tape.take(slice(i, i + batch)), m, device), m)
            for i in range(0, len(tape), batch)
            for m in S.MODES
        ]
        for tape in samples
    ]


@torch.no_grad()
def score(model, cohorts):
    metrics = []
    for examples in cohorts:
        parts = {k: [] for k in S.MODES}
        for ex, k in examples:
            p, v, _ = ex.errors(model)
            parts[k].append(torch.stack((p.mean(1), p[:, -1], v.mean(1)), 1))
        rows = torch.stack([torch.cat(parts[k]).mean(0) for k in S.MODES]).cpu().numpy()
        if not np.isfinite(rows).all():
            raise RuntimeError("nonfinite scores")
        metrics.append(rows)
    # Equal weight to each layout, to ordinary vs stress and to endpoint vs
    # all-time displacement. Do not select on a test or calibration set.
    mat = np.stack(metrics)
    return float(mat[:, :, :2].mean()), mat.tolist()


def fit(kind, recipe, data, dev, *, device="cpu", progress=None):
    if kind == "ridge":
        return M.ridge(data), []
    torch.manual_seed(recipe.seed)
    model = Observer(kind).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=recipe.lr, weight_decay=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, T_max=recipe.epochs, eta_min=recipe.lr * 0.05
    )
    batches = validation(dev, recipe.batch, device)
    rng = np.random.default_rng(recipe.seed)
    record = []
    best = None
    for epoch in range(1, recipe.epochs + 1):
        total = torch.zeros((), device=device)
        order = rng.permutation(len(data))
        for step, start in enumerate(range(0, len(order), recipe.batch)):
            ids = order[start : start + recipe.batch]
            mode = S.MODES[(epoch + step) % len(S.MODES)]
            batch = Example.pack(data.take(ids), mode, device)
            optim.zero_grad(set_to_none=True)
            loss = batch.loss(model)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optim.step()
            total += loss.detach() * len(ids)
        schedule.step()
        objective, metrics = score(model, batches)
        row = dict(
            epoch=epoch,
            loss=float(total) / len(data),
            objective=objective,
            details=metrics,
        )
        record.append(row)
        if best is None or objective < best:
            best = objective
            weights = model.arrays()
        if progress:
            progress(row)
    return weights, record


def compare(model, dev):
    if model.name == "ridge":
        return 0.0
    oracle = Observer(model.name)
    oracle.load_state_dict({k: torch.from_numpy(v) for k, v in model.weights.items()})
    worst = 0.0
    with torch.no_grad():
        for tape in dev:
            for mode in S.MODES:
                small = tape.take(slice(44))
                ex = Example.pack(small, mode, "cpu")
                vel, s = oracle(ex.pair, ex.anchor)
                result = model(S.Evidence.select(small.raw, mode))
                for a, b in (
                    (result.velocity, vel.numpy()),
                    (result.spread, s.exp().numpy()),
                ):
                    worst = max(worst, float(abs(a - b).max()))
                    np.testing.assert_allclose(a, b, atol=1.5e-5, rtol=3e-5)
    return worst


def train(primary, extra, out, kind, recipe, device, verify):
    data, dev, sources = datasets(primary, extra, kind)
    start = perf_counter()

    def report(row):
        print(
            kind,
            row["epoch"],
            round(row["loss"], 6),
            round(row["objective"], 6),
            round(perf_counter() - start, 1),
            flush=True,
        )

    weights, curve = fit(kind, recipe, data, dev, device=device, progress=report)
    difference = compare(M.Model(kind, weights), dev)
    raw = M.numeric(weights)
    log = canonical(curve) + b"\n"
    code = {
        k: digest((T.ROOT / k).read_bytes())
        for k in ("features.py", "model.py", "tapes.py", "signals.py", "train.py")
    }
    manifest = (
        canonical(
            dict(
                format="wheel-observer-1",
                kind=kind,
                recipe=asdict(recipe),
                sources=sources,
                sha=digest(raw),
                curve=digest(log),
                device=device,
                code=code,
                torch=str(torch.__version__),
                numpy=np.__version__,
                check=difference,
                best=min(curve, key=lambda r: r["objective"])["epoch"]
                if curve
                else None,
            )
        )
        + b"\n"
    )
    for fname, content in (
        ("weights.npz", raw),
        ("epochs.json", log),
        ("fit.json", manifest),
    ):
        path = out / kind / fname
        if verify:
            if path.read_bytes() != content:
                raise ValueError("fit mismatch")
        else:
            seal(path, content)
    return M.Model.load(out, kind).key


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("primary", "extra", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("models", choices=M.KINDS, nargs="+")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args()
    if not 1 <= args.threads <= 32:
        p.error("invalid thread count")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(args.device == "cpu")
    for kind in args.models:
        print(
            kind,
            train(
                args.primary,
                args.extra,
                args.out,
                kind,
                Recipe(),
                args.device,
                args.verify,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
