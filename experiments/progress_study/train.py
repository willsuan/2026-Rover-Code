"""Learn from one label per drive using a smooth maximum over causal scores."""

from __future__ import annotations

import argparse
import io
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as f

from rover_replay.records import canonical, digest, natural, seal
from . import evidence, features, model, recordings

SEED = 690589
EPOCHS = 60
EARLY = int(np.searchsorted(evidence.TIMES, evidence.END_EARLY, side="right"))


class Warning(nn.Module):
    def __init__(self, kind):
        super().__init__()
        n = features.WIDTH
        self.blocks = nn.ModuleList()
        if kind != "linear":
            self.input = nn.Linear(n, model.WIDTH)
            n = model.WIDTH
            for dilation in model.RATES:
                self.blocks.append(
                    nn.Conv1d(n, n, 3 if kind == "temporal" else 1, dilation=dilation)
                )
        self.out = nn.Linear(n, 1)

    def forward(self, x):
        if self.blocks:
            x = f.silu(self.input(x)).transpose(1, 2)
            for layer in self.blocks:
                pad = layer.dilation[0] * (layer.kernel_size[0] - 1)
                x = x + f.silu(layer(f.pad(x, (pad, 0))))
            x = x.transpose(1, 2)
        return self.out(x).squeeze(-1)


def maximum(x):
    # The loss is indifferent to a warning at any point in the window.
    # The small smoothness term avoids reducing an entire trajectory to
    # a single timestep during backpropagation.
    return torch.logsumexp(2.0 * x, 1) * 0.5


def risk(s, y, weight):
    early = maximum(s[:, :EARLY])
    entire = maximum(s)
    # Positive examples need one high score early. For negative examples
    # penalize the largest score through the last opportunity.
    return torch.where(y, weight * f.softplus(-early), f.softplus(entire)).mean()


def eligible(t):
    if (t.missed & t.quiet).any() or not t.missed.any() or not t.quiet.any():
        raise ValueError("progress supervision")
    ids = t.missed | t.quiet
    return features.describe(t.inputs.take(ids)), t.missed[ids]


def normalize(x, mean, scale):
    return torch.from_numpy(np.clip((x - mean) / scale, -8.0, 8.0).astype("f4"))


def pack(net, mean, scale):
    w = {k: v.detach().numpy() for k, v in net.state_dict().items()}
    buf = io.BytesIO()
    np.savez(buf, mean=mean, scale=scale, **w)
    return buf.getvalue()


def fit(kind, train, valid, *, epochs=EPOCHS, progress=None):
    natural(epochs, 1, 200)
    if kind not in model.MODELS:
        raise ValueError("warning model")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    obs, y = eligible(train)
    dev, z = eligible(valid)
    mean = obs.mean((0, 1), dtype=float).astype("f4")
    scale = obs.std((0, 1), dtype=float).clip(0.001).astype("f4")
    x = normalize(obs, mean, scale)
    v = normalize(dev, mean, scale)
    weight = 0.5 * float((~y).sum()) / float(y.sum())
    y = torch.from_numpy(y)
    z = torch.from_numpy(z)
    net = Warning(kind)
    optim = torch.optim.AdamW(
        net.parameters(), lr=0.025 if kind == "linear" else 0.004, weight_decay=0.01
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, epochs, eta_min=0.0002)
    best = np.inf
    curve = []
    for epoch in range(1, epochs + 1):
        net.train()
        total = 0.0
        order = rng.permutation(len(x))
        for i in range(0, len(x), 128):
            idx = order[i : i + 128]
            optim.zero_grad(set_to_none=True)
            loss = risk(net(x[idx]), y[idx], weight)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
            optim.step()
            total += float(loss.detach()) * len(idx)
        schedule.step()
        net.eval()
        with torch.no_grad():
            scores = net(v)
            cost = float(risk(scores, z, weight))
            if not np.isfinite(cost):
                raise ValueError("unstable warning model")
            row = dict(epoch=epoch, fit=total / len(x), tune=cost)
            curve.append(row)
            if cost < best:
                best = cost
                selected = row
                payload = pack(net, mean, scale)
                ref = scores.numpy().copy()
        if progress and (epoch == 1 or epoch % 10 == 0):
            progress(f"{kind} {epoch}/{epochs} tune {cost:.6f}")
    portable = model.unpack(payload, kind)
    np.testing.assert_allclose(portable.scores(dev), ref, atol=6.0e-5, rtol=1.0e-5)
    return payload, selected, b"".join(canonical(r) + b"\n" for r in curve)


def train(source, out, kind, *, verify=False, epochs=EPOCHS, progress=None):
    t = recordings.read(source, "fit")
    v = recordings.read(source, "tune")
    blob, winner, curve = fit(kind, t, v, epochs=epochs, progress=progress)
    info = dict(
        format="progress-classifier-1",
        scope="synthetic",
        kind=kind,
        seed=SEED,
        epochs=epochs,
        selected=winner,
        fit=t.identity,
        tune=v.identity,
        code=model.code(),
        training=digest(Path(__file__).read_bytes()),
        weights=digest(blob),
        curve=digest(curve),
        numpy=np.__version__,
        torch=str(torch.__version__),
    )
    meta = canonical(info) + b"\n"
    for k, x in (("weights.npz", blob), ("loss.jsonl", curve), ("model.json", meta)):
        p = out / kind / k
        if verify:
            if p.read_bytes() != x:
                raise ValueError("different progress predictor " + k)
        else:
            seal(p, x)
    return digest(meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("models", nargs="+", choices=model.MODELS)
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    for k in a.models:
        print(
            k,
            train(
                a.source,
                a.out,
                k,
                epochs=a.epochs,
                verify=a.verify,
                progress=lambda x: print(x, flush=True),
            ),
            flush=True,
        )
