"""Train through a lower triangular graph of poses. Inputs exclude all labels."""

from __future__ import annotations
from dataclasses import asdict, dataclass
from pathlib import Path
import argparse
import time

import numpy as np
import torch
from torch import nn

from keyframe_motion import train as base, cohort as archive
from rover_replay.records import digest
from . import capture as C, dataset as D, fusion as F, model as M, validation as V

EPOCHS = 40
BATCH = 80
SEED = 742267


@dataclass(frozen=True)
class Batch:
    vector: torch.Tensor
    index: torch.Tensor
    permitted: torch.Tensor
    delta: torch.Tensor
    recent: torch.Tensor
    heading: torch.Tensor
    earlier: torch.Tensor
    bias: torch.Tensor
    target: torch.Tensor

    def take(self, index):
        return Batch(*(x[index] for x in vars(self).values()))


def tensors(z, dev, center, scale, p):
    n, t = z.yaw.shape
    c, s = np.cos(z.yaw), np.sin(z.yaw)
    rotation = np.stack([c, -s, s, c], axis=-1).reshape(n, t, 2, 2)
    earlier = np.broadcast_to(np.arange(t)[None, :, None], (n, t, 1))
    if (z.anchor < 0).any() or (z.anchor > earlier).any():
        raise ValueError("forward dependency in offset recurrence")
    index = np.concatenate([earlier, z.anchor], axis=-1)
    permit = [np.ones((n, t, 1), bool), z.valid]
    if p.stacked:
        permit.append(z.valid.any(-1, keepdims=True))

    def block(a):
        return torch.tensor(a, dtype=torch.float32)

    return Batch(
        block(M.normalize(z.vector, center, scale)),
        torch.tensor(index, dtype=torch.long),
        torch.tensor(np.concatenate(permit, axis=-1)),
        block(z.delta),
        block(z.recent),
        block(rotation),
        block(z.earlier),
        block(z.bias),
        block(dev.truth[..., :2] - dev.sensor["pose"][..., :2]),
    )


def solve(weights, index, addition, trend):
    """Current visual ties refer to previous offsets. Only carry receives extrapolation."""
    n, t, _ = weights.shape
    old = torch.cat([trend.new_zeros((n, 1, 2)), trend[:, :-1]], dim=1)
    bias = addition + weights[..., :1] * old
    coefficients = weights.new_zeros((n, t, t + 1)).scatter_add(2, index, weights)
    matrix = (
        torch.eye(t, dtype=weights.dtype, device=weights.device)
        - coefficients[:, :, 1:]
    )
    h = torch.linalg.solve_triangular(matrix, bias, upper=False, unitriangular=True)
    prior = torch.cat([h.new_zeros((n, 1, 2)), h[:, :-1]], dim=1)
    return torch.stack([prior + 0.5 * old, h], dim=2).reshape(n, 2 * t, 2)


class Network(nn.Module):
    def __init__(self, p):
        super().__init__()
        if not p.learned:
            raise ValueError("neural filter required")
        self.recipe = p
        h = M.HIDDEN
        self.first = nn.Linear(F.WIDTH, h)
        if p.memory:
            self.cell = nn.GRU(h, h, batch_first=True)
        self.final = nn.Linear(h, M.outputs(p))
        # Initialize near the accurate short visual constraint. Train all logits.
        with torch.no_grad():
            self.final.bias[:5].copy_(torch.tensor([-2.0, 0.0, -1.0, 2.5, 0.0]))

    def forward(self, b):
        p = self.recipe
        v = torch.tanh(self.first(b.vector))
        if p.memory:
            v = v + self.cell(v)[0]
        outputs = self.final(v)
        n = b.permitted.shape[-1]
        mass = torch.softmax(
            outputs[..., :n].masked_fill(~b.permitted, -torch.inf), dim=-1
        )
        shift = torch.zeros_like(b.bias)
        if p.residual:
            delta = torch.tanh(outputs[..., n : n + 2])
            n += 2
            amplitude = mass[..., 1:5].sum(-1, keepdim=True) * (F.LIMIT / np.sqrt(2.0))
            shift = amplitude * (b.heading @ delta.unsqueeze(-1)).squeeze(-1)
        if p.stacked:
            share = mass[..., 5:6]
            shift = shift + share * b.bias
            mass = torch.cat(
                [mass[..., :3] + share * b.earlier, mass[..., 3:5]], dim=-1
            )
        if p.name == "hold":
            impulse = torch.zeros_like(b.bias)
        else:
            tau = torch.sigmoid(outputs[..., n]) * b.permitted[..., 3]
            scale = torch.sigmoid(outputs[..., n + 1]) * b.recent
            delta = b.delta[..., 0, :] + tau[..., None] * (
                b.delta[..., 2, :] - b.delta[..., 0, :]
            )
            dist = torch.linalg.vector_norm(delta, dim=-1).clamp_min(F.HORIZON)
            impulse = delta * (scale * F.HORIZON / dist).unsqueeze(-1)
        displacement = (mass[..., 1:, None] * b.delta).sum(-2) + shift
        a = torch.cat([mass[..., :1], mass[..., 1:3] + mass[..., 3:5]], dim=-1)
        return solve(a, b.index, displacement, impulse)

    def export(self, center, scale):
        arrays = {
            k: v.detach().cpu().numpy().astype(float)
            for k, v in self.state_dict().items()
        }
        return M.Model(self.recipe, dict(arrays, center=center, scale=scale))


def fit(data, dev, p, epochs, progress=None):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    z = F.prepare(data.sensor, p)
    center = z.vector.mean((0, 1))
    scale = z.vector.std((0, 1)).clip(1.0e-4)
    x = tensors(z, data, center, scale, p)
    del z
    val = tensors(F.prepare(dev.sensor, p), dev, center, scale, p)
    net = Network(p)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00010)
    best = None
    history = []
    for epoch in range(1, epochs + 1):
        total = 0.0
        net.train()
        order = rng.permutation(len(x.vector))
        for i in range(0, len(order), BATCH):
            b = x.take(order[i : i + BATCH])
            opt.zero_grad(set_to_none=True)
            loss = base.objective(net(b) - b.target)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            total += len(b.vector) * loss.item()
        schedule.step()
        net.eval()
        with torch.no_grad():
            pred = torch.cat(
                [
                    net(val.take(slice(i, i + BATCH)))
                    for i in range(0, len(val.vector), BATCH)
                ]
            ).numpy()
        positions = dev.sensor["pose"].copy()
        positions[..., :2] += pred
        row = dict(epoch=epoch, loss_cm=total / len(order), **V.score(dev, positions))
        if best is None or row["cost_m"] < best[0]["cost_m"]:
            best = (row, net.export(center, scale), positions)
        history.append(row)
        if progress:
            progress(row)
    epoch, model, expected = best
    result, gates = model.evaluate(dev.sensor)
    gap = float(np.linalg.norm(result - expected, axis=-1).max())
    if gap > 1.0e-5:
        raise ValueError("array-only implementation differs from training output")
    return model, dict(
        history=history,
        epoch=epoch["epoch"],
        max_reader_m=gap,
        validation=V.score(dev, result),
    )


def run(source, folder, arms, verify=False, progress=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data, dev = source.open("train"), source.open("dev")
    D.disjoint(data, dev)
    for arm in arms:
        p = F.Recipe(arm)
        epochs = 2 if source.pilot else EPOCHS
        result, study = fit(data, dev, p, epochs, progress)
        target = folder / arm
        key = archive.save(target / "model.json", M.encode(result), verify)
        record = dict(
            format="precision-fit-1",
            scope="synthetic",
            pilot=source.pilot,
            recipe=asdict(p),
            epoch_count=epochs,
            seed=SEED,
            batch=BATCH,
            model=key,
            parameters=sum(
                a.size
                for k, a in result.weights.items()
                if k not in ("scale", "center")
            ),
            code=D.code(F, M, V),
            driver=digest(Path(__file__).read_bytes()),
            loss=digest(Path(base.__file__).read_bytes()),
            torch=torch.__version__,
            inputs=data.identities | dev.identities,
            **study,
        )
        yield arm, archive.store(target / "fit.json", record, verify)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    C.arguments(p)
    p.add_argument("folder", type=Path)
    p.add_argument("arms", nargs="+", choices=F.LEARNED)
    a = p.parse_args()
    start = time.perf_counter()

    def report(row):
        print(
            row["epoch"],
            round(row["cost_m"] * 1000, 4),
            round(time.perf_counter() - start, 2),
            flush=True,
        )

    source = D.Source(C.paths(a), a.pilot)
    for name, key in run(source, a.folder, a.arms, a.verify, report):
        print(name, key, flush=True)


if __name__ == "__main__":
    main()
