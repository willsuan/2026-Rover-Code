"""Fit a compact ray kernel selector against independent noisy captures."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2 as cv
import numpy as np

from grasp_revisit import trial as T
from grip_search import archive as G
from rover_replay.records import canonical, digest, seal
from . import rays as K

SPLITS = {"fit": (1280000000, 288), "dev": (1280001000, 48), "test": (1280002000, 144)}
WINDOWS = (slice(0, 5), slice(5, 9), slice(0, 9))
RANDOM = 61492


def case(i, seed):
    label = "pick" if i % 4 else T.head_data.TRAIN_TOOLS[(i // 4) % 8]
    style = "holes" if (i // 3) % 4 else T.scene.DISTORTIONS[(i // 12 + i) % 6]
    if i % 3 == 0:
        return G.Small(seed, "low", style, label)
    if i % 3 == 1:
        return T.Scene(seed, T.SHIFTS[(i // 3) % 2], style, label)
    return T.Scene(seed, T.barriers.CASES[(i // 3) % 6], style, label)


def example(item, index):
    """Samples 0–8 and 24–31 are disjoint. Neither reflectance nor labels supervise."""
    look = T.head_data.LOOKS[index]
    camera = T.scene.calibration(item.seed, item.style, look=look)

    def capture(start, n):
        frames, _ = T.scene.sequence(
            item.seed,
            item.label,
            item.style,
            look=look,
            sample=start,
            count=n,
            barriers=item.obstacles(),
        )
        return np.stack([v.depth for v in frames]), np.stack([v.rgb for v in frames])

    z, rgb = capture(0, 9)
    target = K.observe(capture(24, 8)[0], T.scene.F, camera)
    for which in WINDOWS:
        rays = K.observe(z[which], T.scene.F, camera)
        yield K.features(rays, rgb[which]), target


def data(split, pilot=False):
    if split not in ("fit", "dev"):
        raise ValueError("fit data only")
    start, n = SPLITS[split]
    n = (6 if split == "fit" else 3) if pilot else n
    examples = []
    rng = np.random.default_rng(RANDOM + start)
    before = time.monotonic()
    for i in range(n):
        for index in range(2):
            for observed, target in example(case(i, start + i), index):
                valid = observed.rays.valid & target.valid
                # Oversample structure using the inputs only. Never select by
                # the target height or by a simulator mask.
                structure = np.abs(observed.kernels[..., 1]) > 0.009
                high = np.flatnonzero(valid & structure)
                all_rays = np.flatnonzero(valid)
                if not len(high):
                    high = all_rays
                idx = np.r_[rng.choice(all_rays, 320), rng.choice(high, 320)]
                x = observed.signals.reshape(-1, K.SIZES[0])[idx]
                y = observed.kernels.reshape(-1, K.SIZES[-1])[idx]
                t = target.values.ravel()[idx, None]
                examples.append(np.hstack((x, (y - t) * 1000.0)))
        if (i + 1) % 24 == 0:
            print(split, i + 1, n, round(time.monotonic() - before, 1), flush=True)
    return np.concatenate(examples)


def fit(pilot=False):
    import torch
    from torch import nn

    torch.manual_seed(RANDOM)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    x = torch.from_numpy(data("fit", pilot))
    dev = torch.from_numpy(data("dev", pilot))
    c, hidden, k = K.SIZES
    network = nn.Sequential(
        nn.Linear(c, hidden), nn.ReLU(), nn.Linear(hidden, k), nn.Softmax(dim=1)
    )
    adam = torch.optim.AdamW(network.parameters(), lr=0.006)
    batch = 4096
    scores = []
    best = None
    for epoch in range(2 if pilot else 16):
        network.train()
        for order in torch.randperm(len(x)).split(batch):
            b = x[order]
            residual = (network(b[:, :c]) * b[:, c:]).sum(1)
            loss = residual.square().mean()
            adam.zero_grad()
            loss.backward()
            adam.step()
        with torch.no_grad():
            network.eval()
            z = dev[:, :c]
            pred = network(z)
            estimator = K.Model(*(w.numpy().copy() for w in network.parameters()))
            alt = estimator.weights(z.numpy())
            if not np.allclose(alt, pred.numpy(), atol=2e-6, rtol=2.0e-5):
                raise ValueError("inference changed")
            err = ((alt * dev[:, c:].numpy()).sum(1) ** 2).mean(dtype=np.float64)
        scores.append(float(err))
        print(epoch + 1, round(err, 6), flush=True)
        if err == min(scores):
            best = estimator
    return dict(
        format="grasp-kernels-v1",
        scope="synthetic",
        input=digest(Path(K.__file__).read_bytes()),
        trainer=digest(Path(__file__).read_bytes()),
        capture=digest(Path(T.scene.__file__).read_bytes()),
        versions=dict(
            numpy=np.__version__, opencv=cv.__version__, torch=torch.__version__
        ),
        seed=RANDOM,
        pilot=pilot,
        fit_rays=len(x),
        dev_rays=len(dev),
        kernels=list(K.KERNELS),
        sizes=list(K.SIZES),
        dev_mm2=scores,
        weights=[p.tolist() for p in best.params],
        key=best.key,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    doc = fit(a.pilot)
    raw = canonical(doc) + b"\n"
    if a.verify:
        if a.output.read_bytes() != raw:
            raise ValueError("different learned weights")
    else:
        seal(a.output, raw)
    print("weights", K.Model.load(a.output).key, "file", digest(raw))


if __name__ == "__main__":
    main()
