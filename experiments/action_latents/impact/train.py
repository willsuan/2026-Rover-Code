"""Matched, deterministic CPU fits on single, split and diagnostic outcomes."""

from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from rover_replay.records import canonical, digest, parse, seal
from .. import corpus, fit
from . import data, predictor, surface

BATCH = 64
EPOCHS = 24


def code():
    files = (
        "surface.py",
        "data.py",
        "predictor.py",
        "train.py",
        "../cache.py",
        "../table.py",
        "../forecast.py",
        "../evaluation.py",
        "../../contact_study/evidence.py",
        "../../terrain_forecast/tracks.py",
        "../../terrain_forecast/preview.py",
        "../../terrain_forecast/sensor.py",
        "../../single_survey/model.py",
        "../../single_survey/project.py",
        "../../hazard_map/features.py",
        "../../hazard_map/predict.py",
    )
    return {k: digest((Path(__file__).parent / k).read_bytes()) for k in files}


def encode(model):
    weights = {k: t.detach().numpy() for k, t in model.state_dict().items()}
    if any(not np.isfinite(x).all() or abs(x).max() > 200 for x in weights.values()):
        raise ValueError("bad physical predictor")
    return corpus.encode(weights)


def decode(blob, name):
    if len(blob) > 500_000:
        raise ValueError("unexpected parameter archive")
    net = predictor.Dynamics(name)
    state = net.state_dict()
    fixed = dict(net.named_buffers())
    with np.load(BytesIO(blob), allow_pickle=False) as arrays:
        if sorted(arrays.files) != sorted(state):
            raise ValueError("incomplete physical model")
        for k, t in state.items():
            v = arrays[k]
            if (
                v.shape != tuple(t.shape)
                or v.dtype != np.float32
                or not np.isfinite(v).all()
                or abs(v).max() > 200
                or k in fixed
                and not np.array_equal(v, t.detach().numpy())
            ):
                raise ValueError("wrong model parameter")
            state[k] = torch.from_numpy(v)
    net.load_state_dict(state)
    return net.eval().requires_grad_(False)


@torch.no_grad()
def infer(net, dataset, batch=128):
    net.eval()
    predictions = []
    for i in range(0, len(dataset), batch):
        predictions.append(net(dataset.batch(slice(i, i + batch))))
    return {k: torch.cat([y[k] for y in predictions], 0) for k in predictions[0]}


def validate(model, dev):
    prediction = infer(model, dev)
    d = prediction["physical"][:, :, -1] - dev.results["physical"][:, :, -1]
    q = prediction["logit"].sigmoid()
    hit = dev.results["first"] < 4
    position = d[..., :2].norm(dim=-1)
    angle = d[..., 2]
    yaw = torch.atan2(angle.sin(), angle.cos()).abs()
    slip = d[..., 3].abs()
    brier = (q - hit.float()).square()
    a, b, c, f = (
        torch.stack((position, yaw, slip, brier), -1).double().mean((0, 1)).tolist()
    )
    return dict(
        position=a, yaw=b, slip=c, brier=f, objective=a + 0.4 * b + 0.25 * c + f
    )


def one(train, dev, name, seed, epochs):
    if (
        train.part != "fit"
        or dev.part != "dev"
        or train.fault != "clean"
        or dev.fault != "clean"
        or train.hashes["source"] == dev.hashes["source"]
        or seed not in predictor.SEEDS
        or epochs not in (2, EPOCHS)
        or len(train) % BATCH
        or not len(train)
    ):
        raise ValueError("complete matched fitting data required")
    torch.manual_seed(seed)
    model = predictor.Dynamics(name)
    rng = torch.Generator().manual_seed(seed + 11)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.002, weight_decay=0.001, foreach=False
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.0001
    )
    best = blob = None
    curve = []
    for epoch in range(1, epochs + 1):
        total = {}
        model.train()
        for key in torch.randperm(len(train), generator=rng).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            predicted = model(train.batch(key))
            loss, parts = predictor.criterion(model, predicted, train.labels(key))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
            optimizer.step()
            for k, v in dict(loss=loss, **parts).items():
                total[k] = total.get(k, 0.0) + float(v.detach()) * len(key)
        schedule.step()
        score = validate(model, dev)
        record = dict(
            epoch=epoch, train={k: t / len(train) for k, t in total.items()}, dev=score
        )
        curve.append(record)
        if best is None or score["objective"] < best["dev"]["objective"]:
            best = record
            blob = encode(model)
    if validate(decode(blob, name), dev) != best["dev"]:
        raise ValueError("development score changed after loading")
    return dict(
        epoch=best["epoch"],
        curve=curve,
        weights=digest(blob),
        parameters=sum(p.numel() for p in model.parameters()),
    ), blob


def key(name, seed):
    return f"{name}-{seed}"


def build(root, out, *, pilot=False, verify=False):
    start = perf_counter()
    train, dev = (data.load(root, k, pilot=pilot) for k in ("fit", "dev"))
    seconds = dict(preparation=perf_counter() - start, fits={})
    print(
        "Prepared", len(train), len(dev), round(seconds["preparation"], 2), flush=True
    )
    epochs = 2 if pilot else EPOCHS
    runs = {}
    for seed in predictor.SEEDS:
        for method in predictor.METHODS:
            tag = key(method, seed)
            t0 = perf_counter()
            record, blob = one(train, dev, method, seed, epochs)
            elapsed = perf_counter() - t0
            seconds["fits"][tag] = elapsed
            runs[tag] = record
            corpus.write_once(out / (tag + ".npz"), blob, verify)
            print(
                tag,
                record["epoch"],
                record["curve"][record["epoch"] - 1]["dev"],
                round(elapsed, 2),
                flush=True,
            )
    raw = canonical(
        dict(
            version="first-event-1",
            pilot=pilot,
            code=code(),
            surface=surface.SURVEY,
            counts=[len(train), len(dev)],
            batch=BATCH,
            epochs=epochs,
            train=train.hashes,
            dev=dev.hashes,
            versions=dict(numpy=np.__version__, torch=str(torch.__version__)),
            runs=runs,
        )
    )
    corpus.write_once(out / "fit.json", raw, verify)
    read(out, digest(raw), pilot=pilot)
    return digest(raw), seconds


def read(out, expected, *, pilot=False):
    raw = (out / "fit.json").read_bytes()
    info = parse(raw)
    names = {key(k, s) for k in predictor.METHODS for s in predictor.SEEDS}
    if (
        digest(raw) != expected
        or canonical(info) != raw
        or info["pilot"] is not pilot
        or info["version"] != "first-event-1"
        or info["surface"] != surface.SURVEY
        or info["code"] != code()
        or not pilot
        and info["counts"] != [6144, 1024]
        or info["train"]["source"] == info["dev"]["source"]
        or info["batch"] != BATCH
        or info["epochs"] != (2 if pilot else EPOCHS)
        or set(info["runs"]) != names
    ):
        raise ValueError("invalid impact model record")
    systems = {k: [] for k in predictor.METHODS}
    for name in systems:
        for seed in predictor.SEEDS:
            tag = key(name, seed)
            record = info["runs"][tag]
            blob = (out / (tag + ".npz")).read_bytes()
            curve = record["curve"]
            if (
                digest(blob) != record["weights"]
                or [r["epoch"] for r in curve] != list(range(1, info["epochs"] + 1))
                or record["epoch"]
                != min(curve, key=lambda c: c["dev"]["objective"])["epoch"]
            ):
                raise ValueError("wrong development selection")
            systems[name].append(decode(blob, name))
    return systems, info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--timing", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    fit.configure("cpu")
    signature, timing = build(args.root, args.out, pilot=args.pilot, verify=args.verify)
    if args.timing:
        seal(args.timing, canonical(timing))
    print(signature, flush=True)
