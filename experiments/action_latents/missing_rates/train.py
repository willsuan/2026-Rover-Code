"""Learn from past response measurements only. No future arrays are requested."""

from __future__ import annotations
import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rover_replay.records import canonical, digest
from .. import corpus
from . import archive, photometry, response

BATCH = 64


def observations(root, part, *, pilot):
    if part not in ("fit", "dev"):
        raise ValueError("training inputs only")
    src = root / "source"
    cfg, entries, stamp = corpus.catalog(src, part)
    if (
        cfg["groups"] % BATCH
        or not pilot
        and cfg != corpus.recipe(part, corpus.COUNTS[part])
    ):
        raise ValueError("incomplete training panel")
    names = ("past", "gyro", "encoder", "video")
    groups = [corpus.read(src, part, item, keys=names) for item in entries]
    return {k: np.concatenate([v[k] for v in groups]) for k in names}, stamp


@dataclass(frozen=True)
class Examples:
    images: torch.Tensor
    update: torch.Tensor
    error: torch.Tensor
    interval: torch.Tensor
    part: str

    def __len__(self):
        return len(self.images)

    def batch(self, idx):
        return self.images[idx], self.update[idx], self.error[idx], self.interval[idx]


def examples(family, group, part):
    tables = []
    past = group["past"]
    for history, video in zip(past, group["video"], strict=True):
        prior = family.prior(history)
        features = photometry.evidence(video, prior.arc)
        if features is None:
            raise ValueError("unsupported optical training observation")
        tables.append((features, prior.gain(), prior.mean))
    surface, gain, mean = (np.stack(field) for field in zip(*tables, strict=True))
    actual = response.tangential(group["gyro"], group["encoder"])
    error = actual - mean

    def tensor(a):
        return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))

    return Examples(
        tensor(photometry.views(surface)),
        tensor(gain),
        tensor(error),
        tensor(response.increments(error)),
        part,
    )


def layers():
    return nn.Sequential(
        nn.Linear(photometry.WIDTH, 64),
        nn.SiLU(),
        nn.Linear(64, 32),
        nn.SiLU(),
        nn.Linear(32, 2),
    )


def predict(model, images):
    z = model(images)
    sym = 0.5 * (z[:, :, 0] + z.new_tensor([1.0, -1.0]) * z[:, :, 1])
    return sym.tanh() * sym.new_tensor(photometry.SCALE.tolist())


def evaluate(model, batch):
    images, gain, delta, travel = batch
    innovations = predict(model, images)
    estimate = (gain @ innovations.reshape(len(gain), 1, 6, 1)).squeeze(-1)
    residual = estimate - delta
    rpm = residual[..., 1:].abs().mean()
    yaw = residual[..., 0].abs().mean()

    def smooth(x):
        return F.smooth_l1_loss(x, torch.zeros_like(x), beta=0.5)

    sequence = smooth(residual / 0.01)
    displacement = smooth((innovations - travel) / travel.new_tensor([0.006, 0.004]))
    return dict(loss=sequence + 0.35 * displacement, wheel_mps=rpm, yaw_rad_s=yaw)


def optimize(fit, dev, seed, epochs):
    if (
        fit.part != "fit"
        or dev.part != "dev"
        or epochs not in (2, archive.EPOCHS)
        or seed not in archive.SEEDS
    ):
        raise ValueError("unknown learning recipe")
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 31)
    net = layers()
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.002, weight_decay=0.001, foreach=False
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0001)
    curve = []
    best = blob = None
    for epoch in range(epochs):
        net.train()
        for idx in torch.randperm(len(fit), generator=gen).split(BATCH):
            opt.zero_grad(set_to_none=True)
            result = evaluate(net, fit.batch(idx))
            loss = result["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 3.0, error_if_nonfinite=True
            )
            opt.step()
        schedule.step()
        with torch.no_grad():
            net.eval()
            score = {
                k: float(v) for k, v in evaluate(net, dev.batch(slice(None))).items()
            }
            if not np.isfinite(list(score.values())).all():
                raise ValueError("nonfinite checkpoint score")
            curve.append(score)
            if best is None or score["loss"] < curve[best]["loss"]:
                best = epoch
                blob = corpus.encode(
                    {k: t.numpy() for k, t in net.state_dict().items()}
                )
                archive.arrays(blob, archive.SHAPES, np.float32)
    return dict(curve=curve, epoch=best + 1, weights=digest(blob)), blob


def build(root, out, *, pilot, verify):
    start = perf_counter()
    groups = {}
    ids = {}
    for part in ("fit", "dev"):
        group, ids[part] = observations(root, part, pilot=pilot)
        if part == "fit":
            family = response.Family.fit(group["past"], group["gyro"], group["encoder"])
        groups[part] = examples(family, group, part)
        print("prepared", part, len(groups[part]), flush=True)
    counts = {k: len(v) for k, v in groups.items()}
    seconds = dict(prepare=perf_counter() - start, runs={})
    response_blob = corpus.encode(vars(family))
    corpus.write_once(out / "response.npz", response_blob, verify)
    epochs = 2 if pilot else archive.EPOCHS
    runs = {}
    for seed in archive.SEEDS:
        start = perf_counter()
        report, blob = optimize(groups["fit"], groups["dev"], seed, epochs)
        seconds["runs"][str(seed)] = perf_counter() - start
        runs[str(seed)] = report
        corpus.write_once(out / f"optical-{seed}.npz", blob, verify)
        print(seed, report["epoch"], report["curve"][report["epoch"] - 1], flush=True)
    info = canonical(
        dict(
            version="response-1",
            files=archive.code(),
            source=ids,
            counts=counts,
            pilot=pilot,
            response=digest(response_blob),
            seeds=list(archive.SEEDS),
            epochs=epochs,
            batch=BATCH,
            runs=runs,
            torch=str(torch.__version__),
        )
    )
    corpus.write_once(out / "fit.json", info, verify)
    archive.Reader.load(out, digest(info), pilot=pilot)
    return seconds, digest(info)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--timing", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    elapsed, d = build(a.root, a.out, pilot=a.pilot, verify=a.verify)
    print(d)
    if a.timing:
        corpus.write_once(a.timing, canonical(elapsed), False)


if __name__ == "__main__":
    main()
