"""Train and export a shared, order-independent pair of tool-head encoders."""

from __future__ import annotations

import argparse
import io
from pathlib import Path
import time

import cv2 as cv
import numpy as np
import torch
import onnx
from torch import nn
from torch.nn import functional as F

from rover_replay.records import parse, digest, canonical, seal
from .head_data import schedule, SHAPE
from .model import conv
from .head_observer import score, HeadObserver


class Twin(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            conv(4, 12, 2),
            conv(12, 20, 2),
            conv(20, 24),
            conv(24, 28, 2),
            conv(28, 32),
            nn.Flatten(),
            nn.Linear(32 * 5 * 10, 56),
            nn.SiLU(),
        )
        self.one = nn.Linear(56, 1)
        self.pair = nn.Sequential(
            nn.Linear(112, 32), nn.SiLU(), nn.Dropout(0.1), nn.Linear(32, 1)
        )

    def forward(self, x):
        z = self.encode(x).reshape(-1, 2, 56)
        u, v = z[:, 0], z[:, 1]
        mean = (u + v) * 0.5
        joined = self.pair(torch.cat([mean, torch.abs(u - v)], 1))
        return torch.cat([joined, self.one(u), self.one(v)], 1)


def read(root, split):
    info = parse((root / (split + ".json")).read_bytes())
    path = root / (split + ".npz")
    tasks = schedule(split)
    if (
        info["split"] != split
        or info["scope"] != "synthetic-head"
        or info["sha256"] != digest(path.read_bytes())
        or info["scheduled"] != len(tasks)
        or info["start_seed"] != tasks[0][0]
    ):
        raise ValueError("data binding")
    with np.load(path, allow_pickle=False) as arr:
        x, y, ids = arr["x"], arr["target"], arr["job"]
    if (
        x.shape != (len(y), *SHAPE)
        or x.dtype != np.uint8
        or y.dtype != np.uint8
        or ids.shape != (len(y),)
        or len(y) != info["retained"]
        or not len(y)
        or ids.min() < 0
        or ids.max() >= len(tasks)
        or np.any(np.diff(ids) <= 0)
        or not np.array_equal(y, [tasks[i][2] == "pick" for i in ids])
    ):
        raise ValueError("unexpected data rows")
    return x, y, info


def normalized(x):
    return (x.flatten(0, 1).float() / 127.5 - 1).contiguous(
        memory_format=torch.channels_last
    )


def train(x, y, epochs, device, seed):
    torch.manual_seed(seed)
    net = Twin().to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.002)
    anneal = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00008)
    inputs = torch.as_tensor(x, device=device)
    labels = torch.as_tensor(y, device=device, dtype=torch.float32)[:, None]
    loss = []
    for epoch in range(epochs):
        total = 0.0
        net.train()
        for k, idx in enumerate(torch.randperm(len(x), device=device).split(96)):
            # Both views receive the same horizontal reflection. Offsets simulate
            # small errors in the axis fit without synthesizing unseen depth.
            value = normalized(inputs[idx])
            if (k + epoch) % 2:
                value = value.flip(-1)
            dy, dx = torch.randint(0, 5, (2,)).tolist()
            value = F.pad(value, (2, 2, 2, 2), mode="replicate")[
                :, :, dy : dy + 40, dx : dx + 80
            ]
            logits = net(value)
            target = labels[idx]
            main = F.binary_cross_entropy_with_logits(logits[:, :1], target)
            views = F.binary_cross_entropy_with_logits(
                logits[:, 1:], target.expand(-1, 2)
            )
            objective = main + 0.35 * views
            if not torch.isfinite(objective):
                raise ValueError("non-finite loss")
            opt.zero_grad(set_to_none=True)
            objective.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            total += float(objective.detach()) * len(idx)
        anneal.step()
        loss.append(total / len(x))
        print(epoch + 1, round(loss[-1], 6), flush=True)
    return net.eval().cpu(), loss


@torch.inference_mode()
def predict(net, x):
    return np.concatenate(
        [net(normalized(batch)).numpy() for batch in torch.from_numpy(x).split(96)]
    )


def metrics(logits, y, cutoff):
    values = score(logits)
    predicted = values >= cutoff
    return dict(
        total=len(y),
        positive=int(y.sum()),
        hits=int(predicted[y == 1].sum()),
        wrong=int(predicted[y == 0].sum()),
        peak_negative=float(max(values[y == 0])),
        positive_median=float(np.median(values[y == 1])),
    )


def fit(root, out, seed, epochs, device):
    x, y, info = read(root, "fit")
    t = time.perf_counter()
    model, history = train(x, y, epochs, device, seed)
    seconds = time.perf_counter() - t
    del x, y
    vx, vy, tuning = read(root, "tune")
    predictions = predict(model, vx)
    # A guard band above every negative on the separate tuning partition.
    # This is an empirical cut, with no promised error rate outside this data.
    cutoff = max(1.0, float(max(score(predictions)[vy == 0])) + 0.75)
    state = io.BytesIO()
    np.savez(state, **{k: v.numpy() for k, v in model.state_dict().items()})
    output = io.BytesIO()
    torch.onnx.export(
        model,
        torch.zeros(SHAPE),
        output,
        opset_version=17,
        dynamo=False,
        input_names=["eyes"],
        output_names=["logits"],
    )
    raw = output.getvalue()
    onnx.checker.check_model(onnx.load_from_string(raw))
    record = dict(
        scope="synthetic-only",
        format="head-v1",
        seed=seed,
        epochs=epochs,
        device=device,
        seconds=seconds,
        history=history,
        fit=info,
        tuning=tuning,
        tune_metrics=metrics(predictions, vy, cutoff),
        sha256=digest(raw),
        state=digest(state.getvalue()),
        cutoff=cutoff,
    )
    seal(out / "head.npz", state.getvalue())
    seal(out / "head.onnx", raw)
    seal(out / "head.json", canonical(record) + b"\n")
    print(canonical(record["tune_metrics"]).decode(), flush=True)


def verify(root, out):
    x, y, data = read(root, "validation")
    net = Twin()
    if (
        digest((out / "head.npz").read_bytes())
        != parse((out / "head.json").read_bytes())["state"]
    ):
        raise ValueError("state mismatch")
    with np.load(out / "head.npz", allow_pickle=False) as state:
        net.load_state_dict({k: torch.from_numpy(state[k]) for k in state.files})
    logits = predict(net.eval(), x)
    observer = HeadObserver(out)
    elapsed = []
    edge = []
    for patch in x:
        t = time.perf_counter_ns()
        edge.append(observer.evaluate(patch))
        elapsed.append((time.perf_counter_ns() - t) / 1e6)
    edge = np.array(edge)
    delta = np.abs(edge - logits)
    drift = int(
        np.sum((score(logits) >= observer.cutoff) != (score(edge) >= observer.cutoff))
    )
    if drift or delta.max() > 0.005:
        raise ValueError("inference drift")
    verdict = dict(
        scope="synthetic-paired-identity",
        data=data,
        opencv=cv.__version__,
        max_abs=float(delta.max()),
        drift=drift,
        p95_ms=float(np.percentile(elapsed, 95)),
        metrics=metrics(edge, y, observer.cutoff),
    )
    seal(out / "validation.json", canonical(verdict) + b"\n")
    print(canonical(verdict).decode())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fit", "verify"))
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=737)
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    if not 1 <= args.epochs <= 100 or not 1 <= args.threads <= 32:
        p.error("fit bounds")
    torch.set_num_threads(args.threads)
    cv.setNumThreads(1)
    if args.action == "fit":
        fit(args.root, args.output, args.seed, args.epochs, args.device)
    else:
        verify(args.root, args.output)


if __name__ == "__main__":
    main()
