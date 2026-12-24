"""Train equal-budget appearance controls and paired consistency penalties."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from hazard_map import blocks, dataset, learn, predict, train
from rover_replay.records import canonical, digest, seal

from .. import model
from . import data, schedule as S


def consistency(output, target, enabled):
    """Gradient reaches both views. Never force agreement with a missing plane."""
    left, right = torch.sigmoid(output[:, 0]).chunk(2, dim=0)
    w = 1.0 + 4.0 * (target[: len(left)] >= predict.LIMIT)
    diff = (left - right).square() * w
    return (diff.mean((1, 2)) * enabled).sum() / enabled.sum().clamp(min=1)


def batch(views, draw):
    first, second = views
    mode, indices = draw.T
    # This copy is confined to one minibatch.
    x = first.features[indices]
    change = mode == 1
    x[change] = second.features[indices[change]]
    x = torch.from_numpy(
        np.ascontiguousarray(x.transpose(0, 2, 3, 1), dtype="f4")
    ).permute(0, 3, 1, 2)
    y = torch.from_numpy(first.height[indices])
    return x, y


def fit(views, dev, arm, epochs, progress):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(S.SEED)
    net = learn.Network("context").to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=0.0025, weight_decay=0.0003, foreach=False
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.00017
    )
    start = perf_counter()
    history = []
    best = None
    n = len(views[0].height)
    for e, draws in enumerate(S.draws(n, arm, epochs), 1):
        net.train()
        total = 0.0
        for draw in draws:
            x, y = batch(views, draw)
            optimizer.zero_grad(set_to_none=True)
            out = net(x)
            loss = learn.objective(out, y)
            if arm == "consistent":
                ix = draw[: S.BATCH // 2, 1]
                enabled = torch.from_numpy(
                    views[0].observed[ix] & views[1].observed[ix]
                )
                loss = loss + S.PENALTY * consistency(out, y, enabled)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 2.0, error_if_nonfinite=True, foreach=False
            )
            optimizer.step()
            total += float(loss.detach())
        scheduler.step()
        net.eval()
        with torch.no_grad():
            outputs = [
                np.concatenate(
                    [
                        net(train.batch(d, slice(i, i + S.BATCH))).cpu().numpy()
                        for i in range(0, len(d.height), S.BATCH)
                    ]
                )
                for d in dev
            ]
        row = dict(epoch=e, objective=total / len(draws), **S.score(outputs, dev))
        history.append(row)
        if progress:
            progress(
                f"{arm} {e} dev {row['lit']:.5f}/{row['plain']:.5f} at {row['threshold']}% in {perf_counter() - start:.2f}s"
            )
        if best is None or row["iou"] > best["iou"]:
            params = train.parameters(net)
            best = row
            expected = [a[:4].copy() for a in outputs]
    predict.validate("context", params)
    for d, ref in zip(dev, expected, strict=True):
        a = predict.raw("context", params, d.features[:4])
        np.testing.assert_allclose(a, ref, atol=2e-4, rtol=2e-5)
    return params, history, best


def run(original, lights, folder, arm, *, pilot=False, verify=False, progress=None):
    kind = S.ARMS[arm]
    views = data.training(original, lights, "fit", pilot, kind)
    dev = data.training(original, lights, "dev", pilot, kind)
    epochs = 2 if pilot else S.EPOCHS
    params, history, best = fit(views, dev, arm, epochs, progress)
    blob = blocks.encode(params)
    doc = dict(
        **model.schema(kind),
        treatment=arm,
        threshold=best["threshold"],
        epoch=best["epoch"],
        context=dataset.context(views[0].spec),
        lighting=dataset.context(views[1].spec),
        fit=[d.identity for d in views],
        dev=[d.identity for d in dev],
        weights=digest(blob),
        recipe=dict(seed=S.SEED, batch_size=S.BATCH, epochs=epochs),
        consistency=S.PENALTY if arm == "consistent" else 0.0,
        history=history,
        torch=str(torch.__version__),
        numpy=np.__version__,
        code={
            m.__name__: digest(Path(m.__file__).read_bytes())
            for m in (data, S, learn, train)
        },
        trainer=digest(Path(__file__).read_bytes()),
    )
    S.validate(doc, arm, pilot)
    for k, payload in (("weights.npz", blob), ("model.json", canonical(doc) + b"\n")):
        path = folder / arm / k
        if verify:
            if path.read_bytes() != payload:
                raise ValueError("lighting training changed")
        else:
            seal(path, payload)
    return model.Model.load(folder / arm, kind).net.identity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "lights", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("arm", choices=S.ARMS)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args()), progress=lambda x: print(x, flush=True)))


if __name__ == "__main__":
    main()
