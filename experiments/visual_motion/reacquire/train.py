"""Fit bounded fusion weights and freeze one recovery method on development."""

from __future__ import annotations
import argparse
import io
from pathlib import Path
import numpy as np
import torch
from torch import nn

from rover_replay.records import digest, canonical, seal
from .. import profile
from . import features as F, cache, model

SEED = 463612


def cost(error):
    return float(error.mean() + 0.25 * np.quantile(error, 0.95))


def offsets(x):
    delta = x["spectral"][:, 0, :2] * x["supported"][:, 0, None]
    target = x["truth"] - x["prior"]
    return delta, target


def constant(x):
    delta, target = offsets(x)
    # Include both endpoints and prefer the prior on exact ties.
    losses = []
    for f in np.linspace(0.0, 1.0, 1001):
        losses.append(np.linalg.norm(delta * f - target, axis=1).mean())
    return np.array([np.argmin(losses) / 1000.0])


def fit(method, a, b, epochs):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    width = F.COUNTS[method]
    net = nn.Sequential(
        nn.Linear(width, 32),
        nn.Tanh(),
        nn.Linear(32, 16),
        nn.Tanh(),
        nn.Linear(16, 1),
        nn.Sigmoid(),
    ).double()
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=0.003, weight_decay=0.001, foreach=False
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.00015
    )
    table = a["spectral"][:, 0, :width]
    center = table.mean(0)
    scale = np.maximum(table.std(0), 0.0001)

    def project(x):
        return torch.from_numpy(
            np.clip((x["spectral"][:, 0, :width] - center) / scale, -6.0, 6.0)
        )

    data = project(a)
    dev = project(b)
    delta, target = map(torch.from_numpy, offsets(a))
    pred, ref = offsets(b)
    best = None
    rows = []
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(data))
        net.train()
        for k in range(0, len(order), 64):
            use = order[k : k + 64]
            optimizer.zero_grad(set_to_none=True)
            error = (net(data[use]) * delta[use] - target[use]) * 1000.0
            square = error.square().sum(dim=1)
            loss = (torch.sqrt(square + 9.0) + 0.002 * square).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            optimizer.step()
        schedule.step()
        net.eval()
        with torch.no_grad():
            alpha = net(dev).numpy()
            error = np.linalg.norm(alpha * pred - ref, axis=1)
            score = cost(error)
            rows.append(
                dict(
                    epoch=epoch,
                    score=score,
                    mean_m=float(error.mean()),
                    p95_m=float(np.quantile(error, 0.95)),
                )
            )
            if best is None or score < best[0]:
                arrays = {"center": center, "scale": scale}
                for i, layer in enumerate((net[0], net[2], net[4]), 1):
                    arrays["w" + str(i)] = layer.weight.detach().numpy().copy()
                    arrays["b" + str(i)] = layer.bias.detach().numpy().copy()
                best = (score, epoch, arrays, alpha.copy())
    _, chosen, arrays, expected = best
    return (
        {method + "_" + k: v for k, v in arrays.items()},
        dict(epoch=chosen, curve=rows),
        expected[:, 0],
    )


def train(directory, root, folder, *, pilot=False, verify=False, progress=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit_rows, a, key_a = cache.read(directory, root, "fit", pilot=pilot)
    dev_rows, b, key_b = cache.read(directory, root, "dev", pilot=pilot)
    if {r["motion"] for r in fit_rows} & {r["motion"] for r in dev_rows}:
        raise ValueError("development motion present in training")
    weights = dict(constant=constant(a))
    curves = {}
    fractions = {}
    epochs = 3 if pilot else 60
    for name in F.COUNTS:
        w, curves[name], fractions[name] = fit(name, a, b, epochs)
        weights.update(w)
        if progress:
            progress(str((name, curves[name]["epoch"])))

    learned = model.Model(weights, "prior")
    for method, out in fractions.items():
        observed = learned.fraction(method, b["spectral"][:, 0])
        if not np.allclose(out, observed, atol=1e-10, rtol=0.0):
            raise ValueError("inference path mismatch")
    scores = {}
    for method, change in F.variants(b, learned).items():
        error = np.linalg.norm(b["prior"] + change - b["truth"], axis=1)
        scores[method] = dict(
            score=cost(error),
            mean_m=float(error.mean()),
            p95_m=float(np.quantile(error, 0.95)),
            worst_m=float(error.max()),
            above80=int((error > 0.08).sum()),
        )
    selected = min(F.METHODS, key=lambda k: scores[k]["score"])
    buf = io.BytesIO()
    np.savez_compressed(buf, **weights)
    raw = buf.getvalue()
    curve = canonical(curves) + b"\n"
    meta = dict(
        format="reacquire-1",
        scope="synthetic",
        camera=profile.PROFILE,
        pilot=pilot,
        seed=SEED,
        epochs=epochs,
        weights=digest(raw),
        curve=digest(curve),
        model=digest(Path(model.__file__).read_bytes()),
        features=digest(Path(F.__file__).read_bytes()),
        train=digest(Path(__file__).read_bytes()),
        fit=key_a,
        dev=key_b,
        scores=scores,
        selected=selected,
        torch=str(torch.__version__),
        numpy=np.__version__,
    )
    info = canonical(meta) + b"\n"
    for name, blob in (
        ("weights.npz", raw),
        ("epochs.json", curve),
        ("selection.json", info),
    ):
        if verify:
            if (folder / name).read_bytes() != blob:
                raise ValueError("different trained artifact " + name)
        else:
            seal(folder / name, blob)
    result = model.Model.load(folder, pilot=pilot, expected_key=digest(info))
    if progress:
        progress(str((selected, scores[selected])))
    return result.key


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "root", "folder"):
        p.add_argument(name, type=Path)
    for name in ("verify", "pilot"):
        p.add_argument("--" + name, action="store_true")
    print(train(**vars(p.parse_args()), progress=lambda x: print(x, flush=True)))


if __name__ == "__main__":
    main()
