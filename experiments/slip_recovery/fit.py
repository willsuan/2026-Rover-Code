"""Compare random augmentation, selected trajectories and worst-fifth loss."""

from __future__ import annotations
import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
import math
import numpy as np
import torch
from torch import nn
from wheel_localization.model import numeric
from ground_motion import train as T
from rover_replay.records import canonical, seal, digest

from . import dataset as D, protocol as P


@dataclass(frozen=True)
class Prepared:
    fit: T.reference.Examples
    val: T.reference.Examples
    panel: T.I.Input
    common: int
    paired: int
    keys: dict


def prepare(data, mode, source, device):
    base, dev, extra, views = data
    training = D.join([base, extra[source]])
    validation = D.join([dev, *views])
    panel = validation.view(mode)
    return Prepared(
        T.pack(training.view(mode), training.truth, device),
        T.pack(panel, validation.truth, device),
        panel,
        len(dev.truth),
        len(views[0].truth),
        {**training.keys, **validation.keys},
    )


def risk(batch, net, recipe):
    path, error, scale = batch.errors(net)
    cost = error.mean(1) + 0.9 * path.mean(1) + 0.6 * path[:, -1]
    # Conditional tail mean in a minibatch. Preserve the earlier detached scale target.
    count = math.ceil(len(cost) * recipe.worst_fraction)
    worst = cost.topk(count).values.mean()
    auxiliary = (error.detach() / scale + torch.log(scale)).mean()
    return (
        (1 - recipe.extra_weight) * cost.mean()
        + recipe.extra_weight * worst
        + 0.001 * auxiliary
    )


def learn(examples, arm, cfg):
    P.source(arm)
    gen = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    train = examples.fit
    val = examples.val
    device = train.features.device
    mode = examples.panel.mode
    net = T.Gate(mode).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.rate, weight_decay=0.005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, cfg.epochs, eta_min=0.04 * cfg.rate
    )
    logs = []
    best = np.inf
    start = perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        ids = gen.permutation(len(train.features))
        total = 0.0
        for i in range(0, len(ids), cfg.batch):
            ix = ids[i : i + cfg.batch]
            batch = train.take(torch.from_numpy(ix).to(device))
            opt.zero_grad(set_to_none=True)
            loss = risk(batch, net, cfg) if arm == "tail" else batch.loss(net)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += len(ix) * float(loss.detach().cpu())
        schedule.step()
        with torch.no_grad():
            endpoint = val.errors(net)[0][:, -1].double().cpu().numpy()
            row = dict(
                epoch=epoch,
                loss=total / len(ids),
                **P.score(endpoint, examples.common, examples.paired),
            )
            if row["objective"] < best:
                best = row["objective"]
                chosen = net.export()
                ref_v, ref_s = (v.cpu().numpy().copy() for v in net(val))
        logs.append(row)
        if epoch == 1 or epoch % 4 == 0:
            print(
                mode,
                arm,
                cfg.seed,
                epoch,
                round(row["objective"], 6),
                round(perf_counter() - start, 2),
                flush=True,
            )
    prediction = chosen(examples.panel)
    delta = max(
        float(np.max(abs(a - b)))
        for a, b in ((ref_v, prediction.velocity), (ref_s, prediction.scale))
    )
    if not 0 <= delta < 3.0e-5:
        raise ValueError("portable approximation drift")
    return chosen, logs, delta


def fit(examples, arm, seed, out, *, pilot=False, verify=False):
    recipe = P.Recipe.make(seed, pilot)
    model, logs, delta = learn(examples, arm, recipe)
    mode = model.mode
    weights = numeric(model.weights)
    curve = canonical(logs) + b"\n"
    meta = dict(
        format="ground-estimate-1",
        experiment="slip-recovery-1",
        scope="synthetic",
        mode=mode,
        arm=arm,
        source=P.source(arm),
        pilot=pilot,
        inputs=examples.keys,
        delta=delta,
        device=str(examples.fit.features.device),
        recipe=asdict(recipe),
        weights=digest(weights),
        epochs=digest(curve),
        best=min(logs, key=lambda r: r["objective"]),
        local=T.I.L.PROFILE,
        camera=T.I.P.PROFILE if mode == "dual" else None,
        versions=dict(torch=str(torch.__version__), numpy=np.__version__),
        code=P.identity(),
    )
    target = P.location(out, arm, seed) / mode
    for name, raw in (
        ("model.npz", weights),
        ("epochs.json", curve),
        ("model.json", canonical(meta) + b"\n"),
    ):
        path = target / name
        if verify:
            if path.read_bytes() != raw:
                raise ValueError("trained checkpoint changed")
        else:
            seal(path, raw)
    return P.load(out, mode, arm, seed, pilot=pilot, keys=examples.keys)[0].key


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("search", "rendered", "earlier", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("names", nargs="+", choices=P.NAMES)
    p.add_argument("--seeds", type=int, nargs="+", choices=P.SEEDS, default=P.SEEDS)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(a.device == "cpu")
    store = D.Inputs(a.search, a.rendered, a.earlier, a.pilot).training()
    current = None
    for name in a.names:
        mode, arm = name.split("-")
        select = (mode, P.source(arm))
        if select != current:
            prepared = prepare(store, *select, a.device)
            current = select
        for seed in a.seeds:
            key = fit(prepared, arm, seed, a.out, pilot=a.pilot, verify=a.verify)
            print(name, seed, key, flush=True)


if __name__ == "__main__":
    main()
