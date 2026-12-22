"""Fit a small dense visibility estimator on local, measured features."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .model import conv, normalize, save
from .surface import N, Surface


class PixelGuard(nn.Module):
    """A small encoder-decoder retaining fine spatial information via skips."""

    def __init__(self):
        super().__init__()
        self.in0 = nn.Sequential(conv(6, 8), conv(8, 8))
        self.in1 = nn.Sequential(conv(8, 16, 2), conv(16, 16))
        self.deep = nn.Sequential(conv(16, 24, 2), conv(24, 24), conv(24, 24))
        self.out1 = nn.Sequential(conv(40, 16), conv(16, 16))
        self.out0 = nn.Sequential(conv(24, 12), conv(12, 8), nn.Conv2d(8, 1, 1))

    def forward(self, x):
        a = self.in0(x)
        b = self.in1(a)
        up = F.interpolate(self.deep(b), scale_factor=2.0, mode="nearest")
        middle = self.out1(torch.cat([b, up], 1))
        return self.out0(
            torch.cat([a, F.interpolate(middle, scale_factor=2.0, mode="nearest")], 1)
        )


def load(path, split):
    with np.load(path, allow_pickle=False) as arr:
        x, y, ids = arr["x"], arr["mask"], arr["index"]
        if (
            arr["split"].item() != split
            or x.shape != (len(ids), 6, N, N)
            or y.shape != (len(ids), N, N)
            or ids.shape != (len(x), 4)
            or x.dtype != np.uint8
            or y.dtype != np.uint8
            or np.max(y) > 1
            or len(np.unique(ids[:, 0])) != len(ids)
        ):
            raise ValueError("unexpected training data")
    return x, y, ids


def train(x, y, epochs, device, seed):
    torch.manual_seed(seed)
    model = PixelGuard().to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0001)
    data = normalize(x, device)
    mask = torch.as_tensor(y, device=device).float().unsqueeze(1)
    history = []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(x), device=device).split(80):
            vx, vy = data[idx], mask[idx]
            # Geometric augmentation transforms input and label together.
            k = (epoch + int(idx[0])) % 4
            vx, vy = torch.rot90(vx, k, (2, 3)), torch.rot90(vy, k, (2, 3))
            if k % 2 == 1:
                vx, vy = vx.flip(2), vy.flip(2)
            opt.zero_grad(set_to_none=True)
            logits = model(vx.contiguous(memory_format=torch.channels_last))
            loss = F.binary_cross_entropy_with_logits(logits, vy, reduction="none")
            p = torch.sigmoid(logits)
            overlap = (2 * (p * vy).sum((2, 3)) + 1) / ((p + vy).sum((2, 3)) + 1)
            value = (
                loss.mean()
                + 0.6 * loss[:, :, 12:20, 12:20].mean()
                + 0.35 * (1 - overlap.mean())
            )
            if not torch.isfinite(value):
                raise ValueError("training diverged")
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            total += len(idx) * float(value.detach())
        schedule.step()
        history.append(total / len(x))
        print(epoch + 1, round(history[-1], 5), flush=True)
    return model.cpu().eval(), history


@torch.no_grad()
def predict(model, x):
    return torch.cat(
        [
            model(normalize(z))[:, 0, N // 2, N // 2]
            for z in np.array_split(x, max(1, len(x) // 64))
        ]
    ).numpy()


def metrics(scores, labels, index, threshold):
    accepted = scores >= threshold
    visible = labels[:, N // 2, N // 2].astype(bool)
    results = {}
    for group, keep in (
        ("natural", index[:, 2] == 0),
        ("extra_cover", index[:, 2] == 1),
    ):
        keep = keep & (index[:, 3] == 1)
        results[group] = dict(
            total=int(keep.sum()),
            visible=int((keep & visible).sum()),
            bad=int((keep & ~visible).sum()),
            accepted_visible=int((keep & visible & accepted).sum()),
            accepted_bad=int((keep & ~visible & accepted).sum()),
        )
    return results


def fit(root, out, epochs, device, seed):
    import onnx

    x, y, ids = load(root / "surface-fit.npz", "fit")
    tx, ty, ti = load(root / "surface-tune.npz", "tune")
    if np.intersect1d(ids[:, 0], ti[:, 0]).size:
        raise ValueError("split overlap")
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    model, loss = train(x, y, epochs, device, seed)
    elapsed = time.monotonic() - start
    save(out / "surface.npz", model)
    scores = predict(model, tx)
    invalid = (ty[:, N // 2, N // 2] == 0) & (ti[:, 3] == 1)
    if invalid.sum() < 20 or not np.isfinite(scores).all():
        raise ValueError("insufficient calibration examples")
    # Minimize unnecessary rejections subject to rejecting at least 95% of
    # known invalid, recentered observations on the tuning split.
    highest = np.sort(scores[invalid])[::-1]
    cutoff = float(np.nextafter(highest[len(highest) // 20], np.float32(np.inf)))
    path = out / "surface.onnx"
    torch.onnx.export(
        model,
        torch.zeros(1, 6, N, N),
        str(path),
        opset_version=17,
        dynamo=False,
        input_names=["patch"],
        output_names=["logits"],
    )
    onnx.checker.check_model(onnx.load(path))
    config = dict(
        format="surface-v1",
        scope="synthetic-only",
        seed=seed,
        device=device,
        training_seconds=elapsed,
        train_examples=len(x),
        loss=loss,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        cutoff=cutoff,
        tune=metrics(scores, ty, ti, cutoff),
    )
    (out / "surface.json").write_text(json.dumps(config, indent=2) + "\n")
    print(config["tune"])


def evaluate(root, out):
    x, y, ids = load(root / "surface-test.npz", "test")
    model = PixelGuard()
    with np.load(out / "surface.npz", allow_pickle=False) as w:
        model.load_state_dict({k: torch.from_numpy(w[k]) for k in w.files})
    scores = predict(model.eval().to(memory_format=torch.channels_last), x)
    net = Surface(out)
    edge = []
    times = []
    for patch in x:
        start = time.perf_counter_ns()
        edge.append(net.score(patch))
        times.append((time.perf_counter_ns() - start) / 1.0e6)
    edge = np.asarray(edge)
    results = dict(
        test=metrics(edge, y, ids, net.cutoff),
        cutoff=net.cutoff,
        crops=len(x),
        max_logit_error=float(abs(edge - scores).max()),
        decision_flips=int(np.sum((scores >= net.cutoff) != (edge >= net.cutoff))),
        onnx_cpu_ms_p50_p95_p99=np.percentile(times, [50, 95, 99]).tolist(),
    )
    with (out / "surface-evaluation.json").open("x") as f:
        json.dump(results, f, indent=2)
    print(results)
    if results["decision_flips"]:
        raise SystemExit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("train", "test"))
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--seed", type=int, default=1903)
    args = p.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    if args.action == "train":
        fit(args.data, args.output, args.epochs, args.device, args.seed)
    else:
        evaluate(args.data, args.output)


if __name__ == "__main__":
    main()
