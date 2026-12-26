"""Fit on grass, pick epochs on a held grass recording, write numeric arrays only."""

from __future__ import annotations

import argparse
from copy import deepcopy
import io
from pathlib import Path
import time

import numpy as np
import torch
from action_latents import capacity
from rover_replay.records import canonical, parse, digest, seal
from . import recordings as rec, mechanics, memory, network as nn


SEEDS = (722801, 725044, 740811)
BATCH = 192
EPOCHS = 24
FORMAT = "track-response-1"


def setup(seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)


def signature():
    paths = [Path(module.__file__) for module in (rec, mechanics, memory, capacity, nn)]
    paths.extend([Path(__file__), Path(__file__).with_name("development.csv")])
    return {p.name: digest(p.read_bytes()) for p in paths}


def numeric(series):
    out = io.BytesIO()
    np.savez_compressed(out, **series)
    return out.getvalue()


def arrays(model):
    return {k: t.detach().cpu().numpy() for k, t in model.state_dict().items()}


def restore(raw, method):
    model = nn.Predictor(nn.DESIGNS[method])
    target = arrays(model)
    state = {}
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        if sorted(archive.files) != sorted(target):
            raise ValueError("unexpected tensor names")
        for name, ref in target.items():
            a = archive[name]
            if (
                a.dtype != np.float32
                or a.shape != ref.shape
                or not np.isfinite(a).all()
            ):
                raise ValueError("invalid model tensor")
            if name in dict(model.named_buffers()) and not np.array_equal(a, ref):
                raise ValueError("changed physical scale")
            state[name] = torch.from_numpy(a)
    model.load_state_dict(state)
    return model.eval()


def write(path, blob, verify):
    if verify:
        if path.read_bytes() != blob:
            raise ValueError("reproduction mismatch for " + path.name)
    else:
        seal(path, blob)
    return digest(blob)


def anchors(panel):
    return dict(
        linear=mechanics.fit(panel, nonlinear=False).dump(),
        nonlinear=mechanics.fit(panel, nonlinear=True).dump(),
        bank=memory.fit(panel).coefficient.tolist(),
    )


def readers(descriptor):
    a = mechanics.Response.load(descriptor["linear"])
    b = mechanics.Response.load(descriptor["nonlinear"])
    if a.nonlinear or not b.nonlinear:
        raise ValueError("wrong response design")
    return a, b, memory.Bank(np.array(descriptor["bank"], float))


def schedule(size, batch=BATCH, *, seed=0):
    if not (type(size) is int and size >= 2 and type(batch) is int and batch >= 2):
        raise ValueError("invalid batch")
    permutation = torch.randperm(size, generator=torch.Generator().manual_seed(seed))
    # Equal partitions with no singleton tail, including the last training rows.
    return torch.tensor_split(permutation, min(size // 2, (size + batch - 1) // batch))


def subset(inputs, ix):
    return {k: v[ix] for k, v in inputs.items()}


@torch.no_grad()
def endpoint(model, inputs, truth):
    model.eval()
    out = model(**inputs)["pose"][:, -1, :2]
    return float(torch.linalg.vector_norm(out - truth[:, -1, :2], dim=-1).mean())


def fit(a, b, fitted, method, seed, epochs, report=None):
    if (
        a.split != "fit"
        or b.split != "dev"
        or not a.active
        or not b.active
        or method not in nn.DESIGNS
        or seed not in SEEDS
        or type(epochs) is not int
        or not 1 <= epochs <= EPOCHS
    ):
        raise ValueError("registered training inputs only")
    setup(seed)
    design = nn.DESIGNS[method]
    _, plant, bank = readers(fitted)
    train, dev = (nn.encode(p.request, plant, bank, design) for p in (a, b))
    truth = nn.tensor(a.trajectory)
    observed = nn.tensor(a.future)
    validation = nn.tensor(b.trajectory)
    model = nn.Predictor(design)
    teacher = (
        deepcopy(model.encoder).eval().requires_grad_(False) if design.latent else None
    )
    optim = torch.optim.AdamW(
        model.parameters(), lr=0.0022, weight_decay=0.001, foreach=False
    )
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, T_max=epochs, eta_min=0.00022
    )
    trace = []
    step = 0
    chosen = None
    top = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        costs = {}
        for ix in schedule(len(a), seed=seed * 100 + epoch):
            optim.zero_grad(set_to_none=True)
            result = model(**subset(train, ix))
            losses = nn.objective(
                result, truth[ix], observed[ix], design, teacher, step
            )
            sum(losses.values()).backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optim.step()
            if teacher is not None:
                nn.average(teacher, model.encoder)
            for name, value in losses.items():
                costs[name] = costs.get(name, 0.0) + float(value.detach()) * len(
                    ix
                ) / len(a)
            step += 1
        decay.step()
        err = endpoint(model, dev, validation)
        if not np.isfinite([err, *costs.values()]).all():
            raise ValueError("non-finite training")
        trace.append(dict(epoch=epoch, development_m=err, loss=costs))
        if err < top:
            top = err
            chosen = deepcopy(model).eval()
        if report is not None:
            report(trace[-1])
    return chosen, trace


def train(root, out, methods, seeds, *, epochs=EPOCHS, pilot=False, verify=False):
    if not methods or not seeds or (epochs != EPOCHS and not pilot):
        raise ValueError("fit budget")
    a, b = (rec.load(root, part) for part in rec.DEVELOPMENT)
    start = time.perf_counter()
    fitted = anchors(a)
    mechanics_id = write(out / "identified.json", canonical(fitted), verify)
    print("identified", mechanics_id, time.perf_counter() - start, flush=True)
    for method in methods:
        for seed in seeds:
            start = time.perf_counter()
            model, history = fit(a, b, fitted, method, seed, epochs)
            raw = numeric(arrays(model))
            loaded = restore(raw, method)
            if numeric(arrays(loaded)) != raw:
                raise ValueError("state parity")
            folder = out / f"{method}-{seed}"
            key = write(folder / "network.npz", raw, verify)
            item = dict(
                format=FORMAT,
                code=signature(),
                prior=mechanics_id,
                weights=key,
                method=method,
                seed=seed,
                epochs=epochs,
                pilot=pilot,
                counts=[len(a), len(b)],
                history=history,
                parameters=sum(t.numel() for t in model.parameters()),
                environment=dict(torch=str(torch.__version__), numpy=np.__version__),
                chosen=min(history, key=lambda e: e["development_m"])["epoch"],
            )
            lock = write(folder / "fit.json", canonical(item), verify)
            print(
                method,
                seed,
                item["chosen"],
                min(e["development_m"] for e in history),
                lock,
                time.perf_counter() - start,
                flush=True,
            )


def read(root, method, seed, prior, *, pilot=False):
    if method not in nn.DESIGNS or seed not in SEEDS:
        raise ValueError("unrecognized predictor")
    folder = root / f"{method}-{seed}"
    raw = (folder / "fit.json").read_bytes()
    desc = parse(raw)
    if (
        canonical(desc) != raw
        or desc["format"] != FORMAT
        or desc["code"] != signature()
        or desc["prior"] != prior
        or desc["method"] != method
        or desc["seed"] != seed
        or desc["pilot"] is not pilot
        or (not pilot and desc["epochs"] != EPOCHS)
        or not len(desc["history"]) == desc["epochs"]
        or desc["chosen"]
        != min(desc["history"], key=lambda h: h["development_m"])["epoch"]
    ):
        raise ValueError("unexpected training record")
    payload = (folder / "network.npz").read_bytes()
    if digest(payload) != desc["weights"]:
        raise ValueError("changed model weights")
    return restore(payload, method), digest(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("methods", nargs="+", choices=tuple(nn.DESIGNS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--verify", action="store_true")
    a = parser.parse_args()
    train(
        a.data,
        a.output,
        a.methods,
        a.seeds,
        epochs=a.epochs,
        pilot=a.pilot,
        verify=a.verify,
    )


if __name__ == "__main__":
    main()
