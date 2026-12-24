"""Fit using stationary bursts and select a cutoff on independent dev scenes."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
import torch

from rover_replay.records import canonical, digest, seal, natural
from . import blocks, dataset, features as f, learn, predict as p


def batch(d, idx):
    # Copy the selected batch only. Shards are read-only after verification.
    a = np.ascontiguousarray(d.features[idx].transpose(0, 2, 3, 1), dtype="f4")
    return torch.from_numpy(a).permute(0, 3, 1, 2)


def score(output, d):
    maps = p.decode(output, d.observed, 50)
    label = d.height >= p.LIMIT
    truth = int(label.sum())
    if not truth:
        raise ValueError("no development obstacles")
    # Uniform 5-percent threshold grid. Prefer the larger cutoff on ties.
    candidates = []
    for cut in p.GRID:
        raised = maps.risk >= cut / 100.0
        tp = int((raised & label).sum())
        union = truth + int(raised.sum()) - tp
        candidates.append((tp / union, cut))
    iou, cut = max(candidates)
    return dict(
        iou=iou,
        threshold=cut,
        mae_m=float(np.mean(abs(maps.height - d.height), dtype=float)),
    )


def parameters(net):
    return {
        k: v.detach().contiguous().cpu().numpy().copy()
        for k, v in net.state_dict().items()
    }


def fit(train, dev, kind, *, epochs, batch_size, seed, progress=None):
    natural(seed, 0, 2**32 - 1)
    natural(epochs, 1, 500)
    natural(batch_size, 1, 128)
    if (
        train.spec["part"] != "fit"
        or dev.spec["part"] != "dev"
        or dataset.context(train.spec) != dataset.context(dev.spec)
    ):
        raise ValueError("training and development split")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = learn.Network(kind).to(memory_format=torch.channels_last)
    optim = torch.optim.AdamW(
        net.parameters(), lr=0.0025, weight_decay=0.0003, foreach=False
    )
    n = len(train.features)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, epochs, eta_min=0.00017
    )
    best = None
    start = perf_counter()
    rows = []
    for epoch in range(1, epochs + 1):
        order = rng.permutation(n)
        net.train()
        train_loss = 0.0
        for first in range(0, n, batch_size):
            idx = order[first : first + batch_size]
            x = batch(train, idx)
            target = torch.from_numpy(train.height[idx])
            optim.zero_grad(set_to_none=True)
            loss = learn.objective(net(x), target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 2.0, error_if_nonfinite=True, foreach=False
            )
            optim.step()
            train_loss += float(loss.detach()) * len(idx) / n
        schedule.step()
        net.eval()
        with torch.no_grad():
            out = np.concatenate(
                [
                    net(batch(dev, slice(i, i + batch_size))).cpu().numpy()
                    for i in range(0, len(dev.height), batch_size)
                ]
            )
        row = dict(epoch=epoch, objective=train_loss, **score(out, dev))
        rows.append(row)
        if progress:
            progress(
                f"{kind} epoch {epoch} loss {train_loss:.5f} dev IoU {row['iou']:.5f} at {row['threshold']}% height {row['mae_m'] * 1000:.3f} mm after {perf_counter() - start:.2f}s"
            )
        if best is None or row["iou"] > best["iou"]:
            best = row
            params = parameters(net)
            selected = out[:8].copy()
    p.validate(kind, params)
    numeric = p.raw(kind, params, dev.features[:8])
    np.testing.assert_allclose(numeric, selected, atol=2e-4, rtol=2e-5)
    return best, params, rows


def run(
    cache,
    folder,
    kind,
    *,
    epochs=20,
    batch_size=32,
    seed=394351,
    verify=False,
    progress=None,
):
    def publish(path, data):
        if verify:
            if path.read_bytes() != data:
                raise ValueError("changed height training " + path.name)
        else:
            seal(path, data)

    dev = dataset.read(cache, "dev")
    train = dataset.read(cache, "fit")
    settings = dict(seed=seed, epochs=epochs, batch_size=batch_size)
    best, params, rows = fit(train, dev, kind, **settings, progress=progress)
    blob = blocks.encode(params)
    meta = dict(
        format=p.VERSION,
        scope="synthetic",
        kind=kind,
        target_m=p.LIMIT,
        channels=list(f.CHANNELS),
        threshold=best["threshold"],
        epoch=best["epoch"],
        context=dataset.context(train.spec),
        fit=train.identity,
        dev=dev.identity,
        weights=digest(blob),
        recipe=settings,
        history=rows,
        torch=str(torch.__version__),
        numpy=np.__version__,
        training=digest(Path(__file__).read_bytes()),
        network=digest(Path(learn.__file__).read_bytes()),
        inference=digest(Path(p.__file__).read_bytes()),
    )
    publish(folder / "weights.npz", blob)
    publish(folder / "model.json", canonical(meta) + b"\n")
    model = p.Model.load(folder)
    return model.identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("kind", choices=p.ARCH)
    parser.add_argument("--seed", type=int, default=394351)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--verify", action="store_true")
    args = vars(parser.parse_args())
    print(run(**args, progress=lambda x: print(x, flush=True)), flush=True)


if __name__ == "__main__":
    main()
