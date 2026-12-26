"""Learn a contrastive camera check using paired histories, with no future labels."""

from __future__ import annotations

from pathlib import Path
import argparse
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import cv2 as cv

from rover_replay.records import canonical, digest, parse, seal
from . import detector, features, histories, motion
from .. import corpus

SEED = 918781
EPOCHS = 24


def sources():
    paths = (
        "motion.py",
        "features.py",
        "detector.py",
        "histories.py",
        "train.py",
        "../render.py",
        "../cache.py",
        "../../terrain_forecast/sensor.py",
        "../../../ros2_ws/src/rover_replay/rover_replay/ground.py",
    )
    return {name: digest((Path(__file__).parent / name).read_bytes()) for name in paths}


class Alignment(nn.Module):
    def __init__(self):
        super().__init__()
        k = detector.CHANNELS
        self.register_buffer("center", torch.zeros(k))
        self.register_buffer("scale", torch.ones(k))
        self.pair = nn.Linear(k, 24)
        self.embed = nn.Linear(24, 12)
        self.fuse = nn.Linear(36, 16)
        self.judge = nn.Linear(16, 1)

    def forward(self, x):
        rows = ((x - self.center) / self.scale).clamp(-8, 8)
        h = F.silu(self.embed(F.silu(self.pair(rows))))
        pool = torch.cat((h.mean(-2), h.amax(-2), h.amin(-2)), dim=-1)
        return self.judge(F.silu(self.fuse(pool))).squeeze(-1)

    def encode(self):
        return corpus.encode(
            {k: v.detach().numpy() for k, v in self.state_dict().items()}
        )


def objective(disagreement):
    if disagreement.ndim != 3 or disagreement.shape[1:] != (corpus.SHARD, corpus.SHARD):
        raise ValueError("same block pairing matrix")
    # Rows index inertial streams, columns index videos. The diagonal is aligned.
    size = disagreement.size(1)
    target = torch.eye(size, dtype=disagreement.dtype)
    cost = F.binary_cross_entropy_with_logits(
        -disagreement, target.expand_as(disagreement), reduction="none"
    )
    on = cost.diagonal(dim1=1, dim2=2).mean()
    off = (cost * (1 - target)).sum() / (len(cost) * size * (size - 1))
    support = disagreement.diagonal(dim1=1, dim2=2)
    retrieval = support + 0.5 * (
        torch.logsumexp(-disagreement, 1) + torch.logsumexp(-disagreement, 2)
    )
    return 0.5 * (on + off) + 0.25 * retrieval.mean()


def devset(data, wheels):
    if data.part != "dev" or data.change != "clean" or len(data) < 99:
        raise ValueError("development histories required")
    keys = histories.STANDARD
    x = np.stack([histories.aligned(data, data.donor(k), wheels) for k in keys])
    supported = np.stack([data.supported[data.donor(k)] for k in keys])
    informative = motion.informative(data.motion, wheels)
    return x, supported, informative


def evaluate(values, supported, informative):
    cutoff = detector.threshold(values[0])
    summary = {}
    for k, s, ok in zip(histories.STANDARD, values, supported, strict=True):
        veto = detector.alarm(s, ok, cutoff)
        summary[k] = dict(
            n=len(s),
            alarms=int(veto.sum()),
            moving=int(informative.sum()),
            moving_alarms=int((veto & informative).sum()),
            unsupported=int((~ok).sum()),
        )
    return summary


def rank(scores):
    return scores["near_view"]["moving_alarms"], scores["wrong_view"]["alarms"]


def one(train, valid, *, wheels, epochs, seed):
    torch.manual_seed(seed)
    x = torch.from_numpy(histories.matrix(train, wheels))
    model = Alignment()
    all_pairs = x.reshape(-1, x.shape[-1])
    model.center.copy_(all_pairs.mean(dim=0))
    model.scale.copy_(all_pairs.std(dim=0).clamp_min(0.001))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.004, weight_decay=0.001, foreach=False
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.0002
    )
    order = torch.Generator().manual_seed(seed + 109)
    dev, support, informative = devset(valid, wheels)
    history = []
    best = None
    best_blob = None
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for indices in torch.randperm(len(x), generator=order).split(4):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model(x[indices]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
            optimizer.step()
            total += float(loss.detach()) * len(indices)
        scheduler.step()
        model.eval()
        # Select using the same numeric scorer that will read the archive.
        blob = model.encode()
        weights = detector.decode(blob)
        values = detector.neural(dev, weights)
        summary = evaluate(values, support, informative)
        record = dict(epoch=epoch, loss=total / len(x), values=summary)
        history.append(record)
        if best is None or rank(summary) > rank(best["values"]):
            best = record
            best_blob = blob
    result = {}
    for name, values in features.simple(dev.reshape(-1, *dev.shape[-2:])).items():
        result[name] = evaluate(values.reshape(dev.shape[:2]), support, informative)
    result["contrastive"] = best["values"]
    selected = max(features.NAMES, key=lambda name: rank(result[name]))
    info = dict(
        epoch=best["epoch"],
        history=history,
        seed=seed,
        method=selected,
        development=result,
        weights=digest(best_blob),
    )
    return info, best_blob


def build(root, out, *, pilot=False, verify=False):
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = perf_counter()
    train, dev = (histories.load(root, part, pilot=pilot) for part in ("fit", "dev"))
    if train.signature == dev.signature:
        raise ValueError("repeated data")
    seconds = dict(preparation=perf_counter() - start)
    runs = {}
    for key in histories.SENSORS:
        start = perf_counter()
        runs[key], blob = one(
            train, dev, wheels=key == "full", epochs=3 if pilot else EPOCHS, seed=SEED
        )
        seconds[key] = perf_counter() - start
        corpus.write_once(out / (key + ".npz"), blob, verify)
        print(
            key,
            runs[key]["method"],
            runs[key]["epoch"],
            round(seconds[key], 2),
            flush=True,
        )
    raw = canonical(
        dict(
            version="synchronization-1",
            pilot=pilot,
            code=sources(),
            versions=dict(
                numpy=np.__version__,
                opencv=cv.__version__,
                torch=str(torch.__version__),
            ),
            counts=[len(train), len(dev)],
            fit=train.signature,
            dev=dev.signature,
            runs=runs,
        )
    )
    corpus.write_once(out / "training.json", raw, verify)
    choice = canonical(
        dict(
            version="association-lock-1",
            pilot=pilot,
            fit=digest(raw),
            selected={k: r["method"] for k, r in runs.items()},
        )
    )
    corpus.write_once(out / "association.json", choice, verify)
    read(out, digest(choice), pilot=pilot)
    return digest(choice), seconds


def read(out, identity, *, pilot=False):
    raw = (out / "training.json").read_bytes()
    info = parse(raw)
    key = (out / "association.json").read_bytes()
    selected = parse(key)
    if (
        canonical(selected) != key
        or digest(key) != identity
        or canonical(info) != raw
        or info["version"] != "synchronization-1"
        or info["pilot"] is not pilot
        or info["code"] != sources()
        or info["fit"] == info["dev"]
        or not pilot
        and info["counts"] != [6144, 1024]
        or set(info["runs"]) != set(histories.SENSORS)
        or selected["fit"] != digest(raw)
        or selected["version"] != "association-lock-1"
        or selected["pilot"] is not pilot
        or set(selected["selected"]) != set(histories.SENSORS)
    ):
        raise ValueError("wrong alignment study")
    models = {}
    for name, values in info["runs"].items():
        best = max(values["history"], key=lambda d: rank(d["values"]))
        candidates = values["development"]
        picked = max(features.NAMES, key=lambda k: rank(candidates[k]))
        blob = (out / (name + ".npz")).read_bytes()
        if (
            len(values["history"]) != (3 if pilot else EPOCHS)
            or values["epoch"] != best["epoch"]
            or values["seed"] != SEED
            or candidates["contrastive"] != best["values"]
            or values["method"] != picked
            or selected["selected"][name] != picked
            or digest(blob) != values["weights"]
        ):
            raise ValueError("wrong compatibility selection")
        models[name] = detector.decode(blob)
    return models, info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--timing", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    identity, seconds = build(args.root, args.out, pilot=args.pilot, verify=args.verify)
    if args.timing:
        seal(args.timing, canonical(seconds))
    print(identity, flush=True)
