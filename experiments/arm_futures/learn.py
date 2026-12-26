"""Fit paired direct, residual and predictive policies on fit episodes only."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import io
from pathlib import Path
import numpy as np
import torch
from grasp_revisit import recording as R
from rover_replay.records import canonical, digest, parse
from . import models as M, trajectory, trial

SEED = 77394
EPOCHS = 48
BATCH = 32
REPLICATES = {k: 3 if k in ("latent", "direct", "residual") else 1 for k in M.KINDS}


def configure():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


@dataclass(frozen=True)
class Dataset:
    observations: M.Observations
    outcomes: torch.Tensor
    rows: list
    key: str

    @classmethod
    def read(cls, root, part, b, pilot=False):
        rows, data, key = trial.load(root, part, b, pilot)
        return cls(
            M.Observations.from_arrays(**{k: data[k] for k in trial.FEATURES}),
            M.normalize(torch.from_numpy(data["labels"])),
            rows,
            key,
        )


def linear(dataset):
    obs = dataset.observations
    active = dataset.outcomes[..., 2] > 0.5
    x = M.lean(obs)[active].double()
    y = (dataset.outcomes[..., :2] - obs.actions[..., 2:])[active].double()
    if not len(y):
        raise ValueError("no verified releases")
    return torch.linalg.solve(
        x.T @ x + 10 * torch.eye(x.shape[1], dtype=x.dtype), x.T @ y
    ).float()


@torch.no_grad()
def development(net, dev):
    obs = dev.observations
    goals = M.requested(obs.state)
    scores, events, p, _ = net(obs, goals)
    y = dev.outcomes
    valid = obs.mask
    ok = y[..., 2] > 0.5
    if not ok.any():
        raise ValueError("missing development outcomes")
    distance = (goals[:, :, None, :] - y[:, None, :, :2]).square().sum(-1)
    target = (-distance / M.TEMPERATURE).masked_fill(~ok[:, None, :], -1.0e4)
    predicted = scores.masked_fill(~valid[:, None, :], -1.0e4)
    kl = (
        target.softmax(-1) * (target.log_softmax(-1) - predicted.log_softmax(-1))
    ).sum(-1)
    report = dict(
        goal_kl=float(kl[ok.any(1)].mean()),
        brier=float(
            (events[valid][:, :3].sigmoid() - y[valid][:, 2:5]).square().mean()
        ),
    )
    if p is not None:
        report["endpoint_mm"] = float(
            M.UNIT * (p[ok] - y[ok][:, :2]).norm(dim=-1).mean()
        )
    return report


def fit(kind, rep, training, dev, *, pilot, teachers=()):
    torch.manual_seed(SEED + rep)
    net = M.Model(kind)
    solver = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.002)
    epochs = 3 if pilot else EPOCHS
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(solver, epochs, eta_min=0.0003)
    active = torch.nonzero(training.observations.mask.any(1), as_tuple=True)[0]
    if len(active) < (2 if pilot else 72):
        raise ValueError("insufficient lifts")
    history = []
    # The same number of optimizer steps and data orders for each method.
    torch.manual_seed(SEED + 1000 + rep)
    for epoch in range(epochs):
        net.train()
        total = 0.0
        for indices in active[torch.randperm(len(active))].split(BATCH):
            obs = training.observations.select(indices)
            goals = M.random_goals(len(indices))
            if kind == "distilled":
                loss = M.imitate(net, teachers, obs, goals)
            else:
                loss = M.supervised(net, obs, training.outcomes[indices], goals)
            solver.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 2.0, error_if_nonfinite=True
            )
            solver.step()
            net.average()
            total += len(indices) * float(loss.detach())
        decay.step()
        if epoch == epochs - 1 or (epoch + 1) % 8 == 0:
            history.append(
                dict(
                    epoch=epoch + 1,
                    loss=total / len(active),
                    **development(net.eval(), dev),
                )
            )
    return net.eval(), history


def identity(key, pilot):
    return dict(
        format="arm-release-policies-v1",
        scope="synthetic",
        pilot=pilot,
        seed=SEED,
        replicates={k: 1 for k in REPLICATES} if pilot else REPLICATES,
        epochs=3 if pilot else EPOCHS,
        calibration=key,
        observer=digest(Path(trial.C.__file__).read_bytes()),
        trajectory=digest(Path(trajectory.__file__).read_bytes()),
        model=digest(Path(M.__file__).read_bytes()),
        trainer=digest(Path(__file__).read_bytes()),
        trial=digest(Path(trial.__file__).read_bytes()),
    )


def training(root, b, output, *, pilot=False, verify=False):
    train = Dataset.read(root, "fit", b, pilot)
    dev = Dataset.read(root, "dev", b, pilot)
    if {r["capture"] for r in train.rows} & {r["capture"] for r in dev.rows}:
        raise ValueError("shared fit and development observations")
    params = {"ridge": linear(train).numpy()}
    logs = {}
    teachers = []
    recipe = identity(b.key, pilot)
    for kind, count in recipe["replicates"].items():
        for rep in range(count):
            net, history = fit(kind, rep, train, dev, pilot=pilot, teachers=teachers)
            if kind == "latent":
                teachers.append(net.requires_grad_(False))
            name = f"{kind}-{rep}"
            logs[name] = history
            for k, v in net.state_dict().items():
                params[name + "." + k] = v.detach().numpy()
            print(name, history[-1], flush=True)
    for key, weights in trajectory.fit(train, teachers).items():
        params["trajectory." + key] = weights
    data = io.BytesIO()
    np.savez_compressed(data, **params)
    file = R.save(output / "policies.npz", data.getvalue(), verify)
    doc = dict(
        **recipe,
        weights=file,
        training=train.key,
        development=dev.key,
        logs=logs,
        numpy=np.__version__,
        torch=torch.__version__,
    )
    return R.save(output / "policies.json", canonical(doc) + b"\n", verify)


@dataclass(frozen=True)
class Policies:
    models: dict
    ridge: torch.Tensor
    meta: dict
    key: str
    paths: dict | None = None

    @classmethod
    def read(cls, root, key, pilot=False):
        raw = (root / "policies.json").read_bytes()
        doc = parse(raw)
        data = (root / "policies.npz").read_bytes()
        if (
            raw != canonical(doc) + b"\n"
            or any(doc.get(k) != v for k, v in identity(key, pilot).items())
            or doc["weights"] != digest(data)
        ):
            raise ValueError("different release predictors")

        def parameter(arrays, name, shape):
            v = arrays.pop(name)
            if v.shape != shape or v.dtype != np.float32 or not np.isfinite(v).all():
                raise ValueError("invalid parameter " + name)
            return torch.from_numpy(v)

        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            arrays = dict(archive)
            if len(arrays) != len(archive.files):
                raise ValueError("duplicate parameter")
        ridge = parameter(arrays, "ridge", (M.LEAN, 2))
        models = {}
        for kind, count in doc["replicates"].items():
            members = []
            for i in range(count):
                net = M.Model(kind)
                values = {
                    k: parameter(arrays, f"{kind}-{i}." + k, w.shape)
                    for k, w in net.state_dict().items()
                }
                net.load_state_dict(values, strict=True)
                members.append(net.eval().requires_grad_(False))
            models[kind] = tuple(members)
        paths = {
            key: parameter(
                arrays, "trajectory." + key, (width, trajectory.N * 3)
            ).numpy()
            for key, width in (
                ("ridge", M.LEAN),
                ("latent", M.LEAN + len(models["latent"]) * (24 + M.DIM)),
            )
        }
        if arrays:
            raise ValueError("unexpected parameters")
        return cls(models, ridge, doc, digest(raw), paths)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    trial.arguments(p)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    configure()
    b = trial.readers(a)
    key = training(a.root, b, a.output, pilot=a.pilot, verify=a.verify)
    if Policies.read(a.output, b.key, a.pilot).key != key:
        raise ValueError("different policy index")
    print(key)


if __name__ == "__main__":
    main()
