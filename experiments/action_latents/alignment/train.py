"""Fit on paired observations only. Reserve disjoint starts for the pair classifier."""

from __future__ import annotations
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from rover_replay.records import canonical, digest
from .. import corpus
from . import archive, compare, model, surface

INIT = 862619
HEAD = 862631
BATCH = 64
EPOCHS = 16
STEPS = 48


def inputs(root, pilot):
    cfg, entries, source = corpus.catalog(root, "fit")
    n = 512 if pilot else corpus.COUNTS["fit"]
    if cfg != corpus.recipe("fit", n):
        raise ValueError("fit population differs")
    parts = []
    for e in entries:
        b = corpus.read(root, "fit", e, keys=("video", "disparity"))
        x, ok = compare.pixels(b["video"][:, -1])
        z = surface.soften(surface.project(b["disparity"]))
        if not ok.all() or not z.usable.all():
            raise ValueError("unsupported nominal training view")
        parts.append((x, z.raised, z.support))
    data = tuple(np.concatenate(rows) for rows in zip(*parts, strict=True))
    if any(len(v) != n for v in data):
        raise ValueError("incomplete fit")
    return data, source


def optimize(arrays, device, paired, epochs):
    torch.manual_seed(INIT)
    reader = model.network().to(device)
    engine = torch.optim.AdamW(reader.parameters(), lr=0.003)
    rng = torch.Generator().manual_seed(INIT + 1)
    columns = [torch.from_numpy(x).to(device) for x in arrays]
    history = []
    for epoch in range(epochs):
        values = []
        for ids in torch.randperm(len(arrays[0]), generator=rng).split(BATCH):
            flip = torch.rand(len(ids), generator=rng).to(device) < 0.5
            x, y, w = [v[ids.to(device)] for v in columns]

            def mirror(v):
                return torch.where(flip.view(-1, *([1] * (v.ndim - 1))), v.flip(-1), v)

            pred = reader(mirror(x))
            loss = model.loss(pred, mirror(y), mirror(w), paired)
            engine.zero_grad(set_to_none=True)
            loss.backward()
            engine.step()
            values.append(loss.detach())
        score = torch.stack(values).mean().item()
        history.append(score)
        print("paired" if paired else "dense", epoch + 1, score, flush=True)
    reader.eval().cpu()
    return reader, history


def refine(reader, arrays):
    x, y, w = arrays
    with torch.no_grad():
        maps = torch.cat(
            [reader(q).sigmoid()[:, 0] for q in torch.from_numpy(x).split(32)]
        ).numpy()

    def pairs(offset):
        return torch.from_numpy(compare.evidence(np.roll(maps, offset, axis=0), y, w))

    examples = torch.stack([pairs(i) for i in (0, 1, 5, 11, 19, 41, 55)])
    center = examples.mean((0, 1))
    scale = examples.std((0, 1), unbiased=False).clamp_min(0.01)
    data = (examples - center) / scale
    torch.manual_seed(HEAD)
    net = nn.Sequential(nn.Linear(21, 16), nn.SiLU(), nn.Linear(16, 1))
    engine = torch.optim.AdamW(net.parameters(), lr=0.02)
    for _ in range(STEPS):
        f = net(data)
        objective = F.softplus(f[0]).mean() + F.softplus(-f[1:]).mean()
        engine.zero_grad(set_to_none=True)
        objective.backward()
        engine.step()
    values = dict(reader.state_dict())
    values.update({"read." + k: v for k, v in net.state_dict().items()})
    values.update(center=center, scale=scale)
    blob = corpus.encode({k: v.detach().numpy() for k, v in values.items()})
    portable = archive.decode(blob, digest(blob))
    parity = float(abs(maps[:32] - archive.infer(x[:32], portable)).max())
    if parity > 1.0e-4:
        raise ValueError("map readout disagrees")
    return blob, float(objective.detach()), parity


def fit(root, out, *, pilot=False, device="cpu", verify=False):
    if device not in ("cpu", "cuda") or (
        device == "cuda" and not torch.cuda.is_available()
    ):
        raise ValueError("requested training device unavailable")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    start = perf_counter()
    arrays, signature = inputs(root, pilot)
    split = 384 if pilot else 5120
    epochs = 2 if pilot else EPOCHS
    rows = {}
    times = {"prepare": perf_counter() - start}
    for name in archive.NAMES:
        start = perf_counter()
        net, history = optimize(
            [v[:split] for v in arrays], device, name == "paired", epochs
        )
        blob, objective, parity = refine(net, [v[split:] for v in arrays])
        times[name] = perf_counter() - start
        corpus.write_once(out / (name + ".npz"), blob, verify)
        rows[name] = dict(
            history=history,
            weights=digest(blob),
            pair_loss=objective,
            portable_error=parity,
            parameters=sum(v.size for v in archive.decode(blob, digest(blob)).values()),
        )
    doc = canonical(
        dict(
            version="stereo-agreement-1",
            pilot=pilot,
            source=signature,
            files=archive.files(),
            runs=rows,
            dense_starts=split,
            pair_starts=len(arrays[0]) - split,
            epochs=epochs,
            batch=BATCH,
            steps=STEPS,
            seeds=[INIT, HEAD],
            device=device,
            torch=str(torch.__version__),
        )
    )
    corpus.write_once(out / "fit.json", doc, verify)
    return digest(doc), times


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--timing", type=Path)
    a = p.parse_args()
    sha, times = fit(a.root, a.out, pilot=a.pilot, device=a.device, verify=a.verify)
    if a.timing:
        if a.verify:
            p.error("time the first pass only")
        corpus.write_once(a.timing, canonical(times), False)
    print("model", sha, flush=True)


if __name__ == "__main__":
    main()
