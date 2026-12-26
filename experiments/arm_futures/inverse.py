"""Hindsight inverse supervision from successful simulation endpoints."""

from __future__ import annotations

import argparse
from dataclasses import replace
import io
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from grasp_revisit import recording as R
from rover_replay.records import canonical, digest, parse
from . import candidates as C, learn, models as M, trial

LIMIT_MM = 9.0


class Inverse(nn.Module):
    """Map a desired two-coordinate endpoint directly to a local release shift."""

    def __init__(self):
        super().__init__()
        self.context = M.Context("inverse")
        self.delta = M.head(24, 2, True)

    def forward(self, obs, goal):
        # The difference between the observed geometric center and the
        # commanded point is known before departure and common to all options.
        center = obs.actions[:, :1, 2:] - obs.actions[:, :1, :2]
        if goal.shape != obs.actions[..., :2].shape or not torch.isfinite(goal).all():
            raise ValueError("unsupported inverse target")
        nominal = goal - center
        queries = replace(obs, actions=torch.cat([nominal, goal], dim=-1))
        residual = self.delta(self.context(queries)).tanh() * (LIMIT_MM / M.UNIT)
        return nominal + residual


@torch.inference_mode()
def infer(models, obs, target):
    if (
        not models
        or target.shape != (len(obs.state), 2)
        or not torch.isfinite(target).all()
        or target.norm(dim=-1).max() > 1.5
        or not obs.mask[:, 0].all()
    ):
        raise ValueError("missing supported inverse query")
    q = target[:, None, :].expand(-1, C.K, -1)
    values = torch.stack([net(obs, q)[:, 0] for net in models]) * M.UNIT
    if not torch.isfinite(values).all():
        raise ValueError("invalid inverse prediction")
    return values.mean(0), values.var(0, unbiased=False).sum(-1).sqrt()


def valid(dataset):
    return dataset.observations.mask & (dataset.outcomes[..., 2] > 0.5)


def fit(training, dev, rep, pilot):
    torch.manual_seed(learn.SEED + rep)
    net = Inverse()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.002)
    epochs = 3 if pilot else learn.EPOCHS
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.0003
    )
    ok = valid(training)
    active = torch.nonzero(ok.any(1), as_tuple=True)[0]
    held = valid(dev)
    if len(active) < (2 if pilot else 72) or not held.any():
        raise ValueError("insufficient verified starts")
    history = []
    torch.manual_seed(learn.SEED + 1000 + rep)
    for epoch in range(epochs):
        net.train()
        total = 0.0
        count = 0
        for i in active[torch.randperm(len(active))].split(learn.BATCH):
            obs = training.observations.select(i)
            achieved = training.outcomes[i, :, :2]
            keep = ok[i]
            predicted = net(obs, achieved)
            loss = F.smooth_l1_loss(
                predicted[keep], obs.actions[..., :2][keep], beta=3 / M.UNIT
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 2.0, error_if_nonfinite=True
            )
            optimizer.step()
            n = int(keep.sum())
            total += n * float(loss.detach())
            count += n
        if count != int(ok.sum()):
            raise ValueError("incomplete inverse supervision")
        schedule.step()
        if epoch == epochs - 1 or (epoch + 1) % 8 == 0:
            with torch.no_grad():
                held_command = net.eval()(dev.observations, dev.outcomes[..., :2])
                error = held_command[held] - dev.observations.actions[..., :2][held]
                history.append(
                    dict(
                        epoch=epoch + 1,
                        train_loss=total / count,
                        dev_command_mae_mm=float(error.norm(dim=-1).mean() * M.UNIT),
                    )
                )
    return net.eval(), history


def identity(key, pilot):
    return dict(
        format="simulated-release-inverse-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        prior=learn.identity(key, pilot),
        implementation=digest(Path(__file__).read_bytes()),
        limit_mm=LIMIT_MM,
        members=1 if pilot else 3,
    )


def train(root, readers, output, pilot, verify):
    data = learn.Dataset.read(root, "fit", readers, pilot)
    dev = learn.Dataset.read(root, "dev", readers, pilot)
    if data.key == dev.key or {r["capture"] for r in data.rows} & {
        r["capture"] for r in dev.rows
    }:
        raise ValueError("overlapping inverse archives")
    info = identity(readers.key, pilot)
    arrays = {}
    histories = []
    for rep in range(info["members"]):
        net, logs = fit(data, dev, rep, pilot)
        histories.append(logs)
        arrays.update({f"{rep}.{k}": v.numpy() for k, v in net.state_dict().items()})
        print(rep, logs[-1], flush=True)
    payload = io.BytesIO()
    np.savez_compressed(payload, **arrays)
    doc = dict(
        **info,
        training=data.key,
        development=dev.key,
        examples=int(valid(data).sum()),
        starts=int(valid(data).any(1).sum()),
        logs=histories,
        weights=R.save(output / "inverse.npz", payload.getvalue(), verify),
        torch=torch.__version__,
        numpy=np.__version__,
    )
    return R.save(output / "inverse.json", canonical(doc) + b"\n", verify)


def load(folder, key, pilot):
    raw = (folder / "inverse.json").read_bytes()
    doc = parse(raw)
    data = (folder / "inverse.npz").read_bytes()
    if (
        raw != canonical(doc) + b"\n"
        or any(doc.get(k) != v for k, v in identity(key, pilot).items())
        or doc["weights"] != digest(data)
        or doc["training"] == doc["development"]
    ):
        raise ValueError("different inverse")
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        arrays = dict(archive)
        if len(arrays) != len(archive.files):
            raise ValueError("duplicate weights")
    models = []
    for i in range(doc["members"]):
        net = Inverse()
        values = {}
        for k, v in net.state_dict().items():
            value = arrays.pop(f"{i}.{k}")
            if (
                value.shape != tuple(v.shape)
                or value.dtype != np.float32
                or not np.isfinite(value).all()
            ):
                raise ValueError("bad inverse parameters")
            values[k] = torch.from_numpy(value)
        net.load_state_dict(values, strict=True)
        models.append(net.eval())
    if arrays:
        raise ValueError("unrecognized inverse parameters")
    return tuple(models), doc, digest(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    trial.arguments(p)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    learn.configure()
    b = trial.readers(a)
    key = train(a.root, b, a.output, a.pilot, a.verify)
    if load(a.output, b.key, a.pilot)[2] != key:
        raise ValueError("unmatched inverse fit")
    print(key)


if __name__ == "__main__":
    main()
