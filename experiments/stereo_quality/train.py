"""Fit and freeze a small stereo confidence model on Middlebury training scenes."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import cv2 as cv
import numpy as np
import torch
from torch import nn

from .archives import FIT, TUNE, sha
from .data import read
from .features import COLUMNS, features
from .policy import POLICIES, predict, probability


def collect(root, names, samples, rng):
    rows = []
    labels = []
    groups = []
    for name in names:
        images, truth = read(root, name)
        for key in POLICIES:
            out = predict(images, key)
            good = out.valid & truth.evaluable
            sel = rng.choice(np.flatnonzero(good), samples, replace=False)
            x = features(images, out)
            y = np.abs(out.disparity - truth.disparity) <= 1.0
            rows.append(x.reshape(-1, len(COLUMNS))[sel])
            labels.append(y.reshape(-1)[sel])
            groups.append((name, key))
        print("sampled", name, flush=True)
    return (
        torch.from_numpy(np.concatenate(rows)),
        torch.from_numpy(np.concatenate(labels).astype(np.float32)),
        groups,
    )


def fit(root: Path, folder: Path, seed=48219, epochs=24, samples=24000):
    if not 1 <= epochs <= 200 or not 500 <= samples <= 48000:
        raise ValueError("training_bounds")
    folder.mkdir(parents=True, exist_ok=False)
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(seed)
    x, y, fit_groups = collect(root, FIT, samples, rng)
    tx, ty, groups = collect(root, TUNE, samples, rng)
    # Equal samples per image and matcher. One output means P(|disparity error| <= 1 px).
    model = nn.Sequential(
        nn.Linear(len(COLUMNS), 16),
        nn.ReLU(),
        nn.Linear(16, 8),
        nn.ReLU(),
        nn.Linear(8, 1),
    )
    optim = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.0005)
    loss = nn.BCEWithLogitsLoss()
    best = float("inf")
    log = []
    for epoch in range(epochs):
        model.train()
        for ix in torch.randperm(len(x)).split(4096):
            optim.zero_grad(set_to_none=True)
            obj = loss(model(x[ix]).view(-1), y[ix])
            obj.backward()
            optim.step()
        model.eval()
        with torch.no_grad():
            pred = model(tx).view(-1)
            value = loss(pred, ty).item()
            log.append(value)
            if value < best:
                state = copy.deepcopy(model.state_dict())
                best = value
        if (epoch + 1) % 4 == 0:
            print(epoch + 1, value, flush=True)
    model.load_state_dict(state)
    output = nn.Sequential(model, nn.Sigmoid()).eval()
    path = folder / "confidence.onnx"
    with torch.no_grad():
        torch.onnx.export(
            output,
            tx[:4],
            str(path),
            opset_version=17,
            dynamo=False,
            input_names=["features"],
            output_names=["reliability"],
            dynamic_axes={"features": {0: "pixels"}, "reliability": {0: "pixels"}},
        )
        ref = output(tx).numpy().ravel()
    # Freeze cutoffs only on the tuning partition. Evaluation images do not set them.
    threshold = {}
    for key in POLICIES:
        pieces = ref.reshape(len(groups), samples)
        subset = np.array([g[1] == key for g in groups])
        threshold[key] = float(np.quantile(pieces[subset], 0.30))
    net = cv.dnn.readNetFromONNX(str(path))
    actual = probability(net, tx.numpy().reshape(len(groups), samples, -1)).ravel()
    diff = float(np.max(np.abs(actual - ref)))
    switched = sum(int(((actual >= v) != (ref >= v)).sum()) for v in threshold.values())
    if diff > 0.0001:
        raise ValueError("export_drift")
    meta = dict(
        scope="offline-stereo-confidence",
        features=COLUMNS,
        model=sha(path),
        seed=seed,
        epochs=epochs,
        samples=samples,
        fit_groups=fit_groups,
        tune_groups=groups,
        training_pixels=len(x),
        tune_pixels=len(tx),
        thresholds=threshold,
        manifest=sha(root / "manifest.json"),
        target="absolute_disparity_error_at_most_one_pixel",
        best_epoch=int(np.argmin(log)) + 1,
        tune_loss=log,
        torch=torch.__version__,
        opencv=cv.__version__,
        numpy=np.__version__,
        onnx_max_difference=diff,
        cutoff_differences=switched,
    )
    (folder / "confidence.json").write_text(
        json.dumps(meta, sort_keys=True, indent=2) + "\n"
    )
    print(best, threshold, diff, switched)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--seed", type=int, default=48219)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--samples", type=int, default=24000)
    a = p.parse_args()
    fit(a.source, a.folder, a.seed, a.epochs, a.samples)
