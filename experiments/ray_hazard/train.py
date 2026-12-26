"""Fit local height corrections and separate evidence of a raised surface."""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2 as cv
import numpy as np
from active_grasp import bundles
from grasp_revisit import recording as R
from rover_replay.records import canonical, digest
from . import data, models as M, observe as O


def fit(key, train, dev, epochs):
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.manual_seed(M.SEED)
    names = O.columns(key)
    network = nn.Sequential(
        nn.Linear(len(names), M.HIDDEN[0]),
        nn.ReLU(),
        nn.Linear(*M.HIDDEN),
        nn.ReLU(),
        nn.Linear(M.HIDDEN[1], 2),
    )
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.004, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.0003
    )
    train = torch.from_numpy(train)
    x = train[:, names].contiguous()
    y = train[:, -1]
    initial = train[:, 1] * O.SCALE
    torch.manual_seed(M.SEED + 1)
    logs = []
    for epoch in range(epochs):
        for i in torch.randperm(len(x)).split(2048):
            out = network(x[i])
            mm = initial[i] + M.LIMIT_MM * out[:, 0].tanh()
            smooth = F.smooth_l1_loss(mm, y[i], beta=2.0)
            occupied = (y[i] >= M.LEVEL_MM).float()
            detection = F.binary_cross_entropy_with_logits(out[:, 1], occupied)
            loss = smooth + 2.0 * detection
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                network.parameters(), 2.0, error_if_nonfinite=True
            )
            optimizer.step()
        schedule.step()
        if epoch == epochs - 1 or (epoch + 1) % 6 == 0:
            with torch.no_grad():
                model = M.Readout(
                    key, tuple(p.detach().numpy().copy() for p in network.parameters())
                )
                values = dev[:, :-1]
                measured = dev[:, -1]
                direct = network(torch.from_numpy(values[:, names].copy())).numpy()
                if not np.allclose(direct, model.raw(values), atol=3e-5, rtol=1e-5):
                    raise ValueError("mismatched numerical readout")
                predicted, z = model(values)
                p = 1.0 / (1.0 + np.exp(-z.clip(-30, 30)))
                logs.append(
                    dict(
                        epoch=epoch + 1,
                        mae_mm=float(
                            np.abs(predicted - measured).mean(dtype=np.float64)
                        ),
                        brier=float(
                            np.square(p - (measured >= M.LEVEL_MM)).mean(
                                dtype=np.float64
                            )
                        ),
                    )
                )
    return model, logs


def train(pilot):
    import torch

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    b = bundles.load()
    cv.setNumThreads(0)
    recipe = M.recipe(pilot)
    examples, fit_key = data.training("fit", b.model, pilot)
    dev, dev_key = data.training("dev", b.model, pilot)
    weights = {}
    losses = {}
    for key in O.MODELS:
        source = examples[key if key in ("clean", "uniform") else "focused"]
        model, logs = fit(key, source, dev["focused"], recipe["epochs"])
        weights[key] = [w.tolist() for w in model.weights]
        losses[key] = logs
        print(key, logs[-1], flush=True)
    return dict(
        **recipe,
        fit=fit_key,
        dev=dev_key,
        rows=len(examples["focused"]),
        validation=len(dev["focused"]),
        held_logs=losses,
        weights=weights,
        key=digest(canonical(weights)),
        torch=torch.__version__,
        numpy=np.__version__,
        opencv=cv.__version__,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    doc = train(a.pilot)
    signature = R.save(a.output, canonical(doc) + b"\n", a.verify)
    if M.load(a.output, a.pilot)[1] != signature:
        raise ValueError("different training receipt")
    print(signature)


if __name__ == "__main__":
    main()
