"""Optimize through the causal pose graph on batches of complete drives."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import math
import time
import numpy as np
import torch
from torch import nn

from . import design as D, model as M, cohort as C

SEED = 631249
EPOCHS = 36
BATCH = 64


@dataclass(frozen=True)
class Batch:
    vector: torch.Tensor
    valid: torch.Tensor
    index: torch.Tensor
    delta: torch.Tensor
    rotation: torch.Tensor
    target: torch.Tensor

    def take(self, idx):
        return Batch(*(a[idx] for a in vars(self).values()))


def tensors(z, signal, target, center, scale):
    v = D.normalize(z.vector, z.present, center, scale)
    c, s = np.cos(z.yaw), np.sin(z.yaw)
    q = np.stack([c, -s, s, c], axis=-1).reshape(*c.shape, 2, 2)
    steps = np.arange(z.yaw.shape[1])[None, :, None]
    if np.any(z.anchor > steps) or np.any(z.anchor < 0):
        raise ValueError("future pose in graph")
    index = np.concatenate([np.broadcast_to(steps, (*c.shape, 1)), z.anchor], axis=-1)
    allowed = np.concatenate([np.ones((*c.shape, 1), bool), z.valid], axis=-1)

    def data(x):
        return torch.tensor(x, dtype=torch.float32)

    return Batch(
        data(v),
        torch.tensor(allowed),
        torch.tensor(index, dtype=torch.long),
        data(z.delta),
        data(q),
        data(target[..., :2] - signal["pose"][..., :2]),
    )


def solve(mass, index, displacement):
    """Vectorize the unrolled filter without letting future edges move past poses.

    Row i weights earlier rows and the initial zero offset. Both the prior
    and a short match often refer to i-1, so those entries have to add.
    """
    n, t, _ = mass.shape
    w = mass.new_zeros(n, t, t + 1).scatter_add(2, index, mass)
    matrix = torch.eye(t, dtype=w.dtype, device=w.device) - w[:, :, 1:]
    offsets = torch.linalg.solve_triangular(
        matrix, displacement, upper=False, unitriangular=True
    )
    return torch.cat((mass.new_zeros(n, 1, 2), offsets), dim=1).repeat_interleave(
        2, dim=1
    )[:, 1:-1]


class Network(nn.Module):
    def __init__(self, p):
        super().__init__()
        h = M.HIDDEN
        self.recipe = p
        self.first = nn.Linear(D.WIDTH, h)
        if p.memory:
            self.cell = nn.GRU(h, h, batch_first=True)
        self.final = nn.Linear(h, 5 if p.residual else 3)

    def forward(self, b):
        y = torch.tanh(self.first(b.vector))
        if self.recipe.memory:
            y = y + self.cell(y)[0]
        out = self.final(y)
        mass = torch.softmax(out[..., :3].masked_fill(~b.valid, float("-inf")), dim=-1)
        dy = torch.sum(mass[..., 1:, None] * b.delta, dim=-2)
        if self.recipe.residual:
            bias = (D.LIMIT / math.sqrt(2)) * torch.tanh(out[..., 3:])
            world = (b.rotation @ bias.unsqueeze(-1)).squeeze(-1)
            dy = dy + mass[..., 1:].sum(-1, keepdim=True) * world
        return solve(mass, b.index, dy)

    def export(self, center, scale):
        arrays = {
            k: v.detach().cpu().numpy().astype(float)
            for k, v in self.state_dict().items()
        }
        return M.Model(self.recipe, dict(arrays, center=center, scale=scale))


def objective(delta):
    # Distances in cm, smoothed by 2 mm at the origin. Penalize large
    # excursions as well as the path and final error of every drive.
    d = torch.sqrt((100 * delta).square().sum(-1) + 0.04)
    tail = 4 * (torch.logsumexp(d / 4, dim=1) - math.log(d.shape[1]))
    return (d[:, -1] + 0.5 * d.mean(dim=1) + 0.25 * tail).mean()


def fit(fit_data, dev, groups, recipe, epochs, progress=None):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    train = D.prepare(fit_data.sensor, recipe)
    check = D.prepare(dev.sensor, recipe)
    center = train.vector.mean((0, 1))
    scale = train.vector.std((0, 1)).clip(1.0e-4)
    x = tensors(train, fit_data.sensor, fit_data.truth, center, scale)
    v = tensors(check, dev.sensor, dev.truth, center, scale)
    network = Network(recipe)
    opt = torch.optim.AdamW(network.parameters(), lr=0.0025, weight_decay=0.001)
    anneal = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00012)
    history = []
    best = None
    for epoch in range(1, epochs + 1):
        network.train()
        total = 0.0
        order = rng.permutation(len(x.vector))
        for i in range(0, len(order), BATCH):
            b = x.take(order[i : i + BATCH])
            opt.zero_grad(set_to_none=True)
            loss = objective(network(b) - b.target)
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            total += len(b.vector) * loss.item()
        anneal.step()
        network.eval()
        with torch.no_grad():
            predicted = torch.cat(
                [
                    network(v.take(slice(i, i + BATCH)))
                    for i in range(0, len(v.vector), BATCH)
                ]
            ).numpy()
        poses = dev.sensor["pose"].copy()
        poses[..., :2] += predicted
        row = dict(
            epoch=epoch, loss_cm=total / len(order), **C.score(dev.truth, poses, groups)
        )
        if best is None or row["cost_m"] < best[0]["cost_m"]:
            best = (row, network.export(center, scale), poses)
        if progress:
            progress(row)
        history.append(row)
    selection, model, expected = best
    actual = model.evaluate(dev.sensor, check)[0]
    mismatch = float(np.linalg.norm(actual - expected, axis=-1).max())
    if mismatch > 1.0e-5:
        raise ValueError("portable reader and training graph disagree")
    return model, dict(
        epoch=selection["epoch"],
        history=history,
        portable_max_m=mismatch,
        validation=C.score(dev.truth, actual, groups),
    )


def run(source, folder, arm, verify=False, progress=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit_data, dev, groups = source.development()
    recipe = D.Recipe(arm, D.schedule(arm))
    epochs = 2 if source.pilot else EPOCHS
    model, study = fit(fit_data, dev, groups, recipe, epochs, progress)
    path = folder / arm
    key = C.save(path / "model.json", M.encode(model), verify)
    doc = dict(
        format="keyframe-fit-1",
        scope="synthetic",
        pilot=source.pilot,
        arm=arm,
        code=C.software(),
        fit=C.digest(Path(__file__).read_bytes()),
        torch=torch.__version__,
        inputs=fit_data.ids | dev.ids,
        parameters=sum(t.size for t in model.weights.values()),
        recipe=asdict(recipe),
        batch=BATCH,
        seed=SEED,
        epochs=epochs,
        model=key,
        **study,
    )
    return C.store(path / "fit.json", doc, verify)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("search", "pool", "data", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("arms", nargs="+", choices=D.LEARNED)
    for flag in ("pilot", "verify"):
        p.add_argument("--" + flag, action="store_true")
    args = p.parse_args()
    source = C.Source(args.search, args.pool, args.data, args.pilot)
    for arm in args.arms:
        start = time.perf_counter()

        def report(row):
            print(
                arm,
                row["epoch"],
                round(1000 * row["cost_m"], 3),
                round(time.perf_counter() - start, 2),
                flush=True,
            )

        print(arm, run(source, args.folder, arm, args.verify, report), flush=True)


if __name__ == "__main__":
    main()
