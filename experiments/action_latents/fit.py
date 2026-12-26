"""Reproducible fitting on fit/development only. All weights are numeric arrays."""

from __future__ import annotations
import argparse
import copy
from dataclasses import asdict, replace
import io
from pathlib import Path
import time

import numpy as np
import torch

from rover_replay.records import canonical, digest, natural, parse, seal
from terrain_forecast.decisions import GOALS
from . import corpus, network, objectives, table

PRIMARY = network.Design()
VARIANTS = {
    "sadl": PRIMARY,
    "supervised": replace(PRIMARY, joint=False, regularizer="none"),
    "plain": replace(PRIMARY, regularizer="none"),
    "variance": replace(PRIMARY, regularizer="variance"),
    "sig": replace(PRIMARY, regularizer="sig"),
    "pooled": replace(PRIMARY, conditional=False),
    "absolute": replace(PRIMARY, residual=False),
    "no_wheels": replace(PRIMARY, wheels=False),
    "no_rgb": replace(PRIMARY, image="none"),
    "frozen": replace(PRIMARY, image="frozen"),
    "hybrid": replace(PRIMARY, image="both"),
    "second": PRIMARY,
    "third": PRIMARY,
    "small": replace(PRIMARY, width=24),
    "student": replace(PRIMARY, width=24, distill=True),
}
ENSEMBLE = ("sadl", "second", "third")


def random_seed(name):
    return {"second": 23027, "third": 23039}.get(name, 23021)


def options(name, precision):
    design = VARIANTS[name]
    return dict(
        fault="clean" if design.wheels else "no_wheels",
        video=precision if design.image in ("frozen", "both") else None,
    )


def goals(device):
    return torch.tensor(GOALS, device=device, dtype=torch.float32)


def software():
    folder = Path(__file__).parent
    return {
        p: digest((folder / p).read_bytes())
        for p in ("table.py", "capacity.py", "network.py", "objectives.py", "fit.py")
    }


def save_state(model, teacher):
    entries = {}
    for label, item in (("world", model), ("teacher", teacher)):
        for k, v in item.state_dict().items():
            a = v.detach().cpu().numpy()
            if not np.isfinite(a).all() or np.max(abs(a)) > 200:
                raise ValueError("invalid fit")
            entries[f"{label}.{k}"] = a
    return corpus.encode(entries)


def restore(blob, design, device):
    if len(blob) > 4_000_000:
        raise ValueError("excessive model size")
    model = network.World(design)
    teacher = network.Sensory()
    with np.load(io.BytesIO(blob), allow_pickle=False) as bundle:
        seen = set()
        for label, item in (("world", model), ("teacher", teacher)):
            state = {}
            for k, v in item.state_dict().items():
                field = f"{label}.{k}"
                a = bundle[field]
                if (
                    a.shape != v.shape
                    or a.dtype != np.float32
                    or not np.isfinite(a).all()
                    or abs(a).max() > 200
                ):
                    raise ValueError("wrong parameter " + k)
                state[k] = torch.from_numpy(a)
                seen.add(field)
            item.load_state_dict(state, strict=True)
        if sorted(seen) != sorted(bundle.files):
            raise ValueError("model contents")
    return model.to(device).eval(), teacher.to(device).eval().requires_grad_(False)


def load(folder, name, device="cpu", *, expected=None):
    root = folder / name
    data = (root / "selection.json").read_bytes()
    desc = parse(data)
    blob = (root / "weights.npz").read_bytes()
    recipe = desc["recipe"]
    curve = (root / "curve.json").read_bytes()
    if (
        canonical(desc) != data
        or desc["version"] != "action-fit-1"
        or recipe["name"] != name
        or recipe["design"] != asdict(VARIANTS[name])
        or recipe["files"] != software()
        or recipe["seed"] != random_seed(name)
        or desc["weights"] != digest(blob)
        or desc["curve"] != digest(curve)
        or (expected is not None and digest(data) != expected)
    ):
        raise ValueError("unexpected model identity")
    epochs = parse(curve)
    if (
        len(epochs) != recipe["epochs"]
        or list(range(1, len(epochs) + 1)) != [e["epoch"] for e in epochs]
        or min(epochs, key=lambda row: row["dev"]["objective"]) != desc["chosen"]
    ):
        raise ValueError("invalid development selection")
    return (*restore(blob, VARIANTS[name], device), desc, digest(data))


@torch.no_grad()
def validate(model, data, g):
    model.eval()
    estimates = []
    for start in range(0, len(data), 128):
        x, y = data.batch(slice(start, start + 128))
        prediction = model(x, g)
        d = prediction["physical"][:, :, -1] - y["physical"][:, :, -1]
        p = prediction["logit"].sigmoid()
        yaw = torch.atan2(d[..., 2].sin(), d[..., 2].cos()).abs()
        estimates.append(
            torch.stack(
                (
                    d[..., :2].norm(dim=-1),
                    yaw,
                    d[..., 3].abs(),
                    (p - y["contact"].float()).square(),
                ),
                -1,
            )
        )
    values = torch.cat(estimates).double().mean((0, 1)).cpu().tolist()
    pos, yaw, slip, brier = values
    return dict(
        position=pos,
        yaw=yaw,
        slip=slip,
        brier=brier,
        objective=pos + 0.4 * yaw + 0.25 * slip + brier,
    )


@torch.no_grad()
def labels(folder, train, g, device):
    if train.part != "fit" or train.fault != "clean":
        raise ValueError("distillation on fit starts only")
    ensemble = []
    ids = {}
    for name in ENSEMBLE:
        model, _, metadata, h = load(folder, name, device)
        if metadata["recipe"]["fit"] != train.hashes:
            raise ValueError("different teacher population")
        ensemble.append(model)
        ids[name] = h
    values = []
    for start in range(0, len(train), 128):
        x, _ = train.batch(slice(start, start + 128))
        predictions = [m(x, g) for m in ensemble]
        votes = []
        for p in predictions:
            votes.append(
                dict(
                    physical=p["physical"],
                    probability=p["logit"].sigmoid(),
                    policy=p["direct"].softmax(-1),
                )
            )
        values.append({k: torch.stack([p[k] for p in votes]).mean(0) for k in votes[0]})
    return {k: torch.cat([row[k] for row in values]) for k in values[0]}, ids


def fit(
    train,
    dev,
    folder,
    name,
    *,
    device="cpu",
    precision="fp32",
    epochs=24,
    batch=64,
    verify=False,
    report=None,
):
    natural(epochs, 1, 120)
    natural(batch, 2, 512)
    design = VARIANTS[name]
    features = options(name, precision)
    expected = set(
        ["source", "observations"] + (["frozen"] if features["video"] else [])
    )
    if (
        train.part != "fit"
        or dev.part != "dev"
        or train.fault != dev.fault
        or train.fault != features["fault"]
        or len(train) < 2
        or not len(dev)
        or train.hashes["source"] == dev.hashes["source"]
        or set(train.hashes) != expected
        or set(dev.hashes) != expected
    ):
        raise ValueError("invalid learning split")
    g = goals(device)
    hints, tutors = labels(folder, train, g, device) if design.distill else (None, {})
    seed = random_seed(name)
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed + 13)
    model = network.World(design).to(device)
    teacher = copy.deepcopy(model.sense).requires_grad_(False).eval()
    recipe = dict(
        name=name,
        design=asdict(design),
        seed=seed,
        files=software(),
        device=device,
        hardware=torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        numpy=np.__version__,
        torch=str(torch.__version__),
        epochs=epochs,
        batch=batch,
        fit=train.hashes,
        dev=dev.hashes,
        groups=[len(train), len(dev)],
        tutors=tutors,
        video=features["video"],
        parameters=sum(p.numel() for p in model.parameters()),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.002, weight_decay=0.001, foreach=False
    )
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.0001
    )
    rows = []
    best = None
    iteration = 0
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train), generator=shuffle).to(device)
        sums = {}
        for index in order.split(batch):
            if len(index) < 2:
                raise ValueError("singleton regularization batch")
            x, y = train.batch(index)
            teaching = (
                {k: v[index] for k, v in hints.items()} if hints is not None else None
            )
            optimizer.zero_grad(set_to_none=True)
            out = model(x, g)
            total, record = objectives.terms(
                model, out, y, teacher, g, iteration, tutor=teaching
            )
            total.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, foreach=False
            )
            optimizer.step()
            network.update_teacher(teacher, model.sense)
            iteration += 1
            for key, value in dict(record, total=total, norm=norm).items():
                sums[key] = sums.get(key, 0.0) + value.detach() * len(index)
        score = validate(model, dev, g)
        row = dict(
            epoch=epoch,
            train={k: float(v.cpu()) / len(train) for k, v in sums.items()},
            dev=score,
            lr=optimizer.param_groups[0]["lr"],
        )
        canonical(row)
        rows.append(row)
        if best is None or score["objective"] < best["dev"]["objective"]:
            best = row
            weights = save_state(model, teacher)
        if report:
            report(epoch, score)
        decay.step()
    curve = canonical(rows)
    config = canonical(
        dict(
            version="action-fit-1",
            recipe=recipe,
            chosen=best,
            curve=digest(curve),
            weights=digest(weights),
        )
    )
    home = folder / name
    for filename, content in (
        ("weights.npz", weights),
        ("curve.json", curve),
        ("selection.json", config),
    ):
        corpus.write_once(home / filename, content, verify)
    check, _, _, signature = load(folder, name, device, expected=digest(config))
    if validate(check, dev, g) != best["dev"]:
        raise ValueError("restored predictor differs at selected epoch")
    return signature, best


def configure(device):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA job has no GPU")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("names", nargs="+", choices=tuple(VARIANTS))
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--video", default="fp32", choices=("fp32", "bf16", "fp16"))
    p.add_argument("--verify", action="store_true")
    p.add_argument("--timing", type=Path)
    a = p.parse_args()
    configure(a.device)
    train = dev = None
    previous = None
    stats = []
    for name in a.names:
        spec = options(name, a.video)
        init = time.perf_counter()
        if spec != previous:
            if previous is not None:
                del train, dev
            train, dev = (
                table.load(a.root, part, device=a.device, **spec)
                for part in ("fit", "dev")
            )
            previous = spec
        start = time.perf_counter()

        def log(epoch, metrics):
            if epoch % 4 == 0 or epoch in (1, a.epochs):
                print(
                    name,
                    epoch,
                    round(metrics["objective"], 6),
                    round(time.perf_counter() - start, 2),
                    flush=True,
                )

        identity, best = fit(
            train,
            dev,
            a.out,
            name,
            device=a.device,
            precision=a.video,
            epochs=a.epochs,
            batch=a.batch,
            verify=a.verify,
            report=log,
        )
        seconds = time.perf_counter() - start
        stats.append(
            dict(
                name=name,
                identity=identity,
                fit_seconds=seconds,
                load_seconds=start - init,
                peak_device_bytes=torch.cuda.max_memory_allocated()
                if a.device == "cuda"
                else None,
            )
        )
        print(name, identity, best["epoch"], best["dev"], round(seconds, 2), flush=True)
        if a.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
    if a.timing:
        seal(a.timing, canonical(stats))


if __name__ == "__main__":
    main()
