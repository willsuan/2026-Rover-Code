"""Convert the fixed-size scorer and compare full decision outputs on CPU."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2 as cv
import numpy as np
import onnx
import torch

from .dataset import load
from .model import SEEDS, restore
from .score import predict, weights
from .shadow import OfflineEnsemble
from .scene import make


def build(models, config, out):
    cfg = json.loads(config.read_text())
    if weights(models) != cfg["models"]:
        raise ValueError("unrecognized calibration weights")
    out.mkdir(parents=True, exist_ok=False)
    sha = {}
    for seed in SEEDS:
        model = restore(models / f"model_{seed}.npz")
        path = out / f"grip_{seed}.onnx"
        torch.onnx.export(
            model,
            torch.zeros(1, 4, 96, 80),
            str(path),
            dynamo=False,
            opset_version=17,
            input_names=["crop"],
            output_names=["logits"],
        )
        onnx.checker.check_model(onnx.load(path))
        sha[str(seed)] = hashlib.sha256(path.read_bytes()).hexdigest()
    index = dict(
        scope="synthetic",
        format="grip-v1",
        sha256=sha,
        thresholds=cfg["thresholds"],
        calibration_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
    )
    (out / "models.json").write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")


def distribution(times):
    return dict(
        count=len(times),
        median_ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95)),
        p99_ms=float(np.percentile(times, 99)),
    )


def verify(test, models, out):
    rows, patches = load(test, "test")
    reference = predict(rows, patches, models)
    net = OfflineEnsemble(out)
    for patch in patches[:20]:
        net.infer(patch)
    times = []
    results = []
    for patch in patches:
        before = time.perf_counter_ns()
        results.append(net.infer(patch))
        times.append((time.perf_counter_ns() - before) * 1e-6)
    single, ensemble = np.asarray(results).T
    actual = dict(
        single=single,
        ensemble=ensemble,
        joint=ensemble + 18.0 * (rows["template"] - 0.75),
    )
    diffs = {}
    for key, obs in actual.items():
        decisions = {}
        for mode, cut in net.thresholds.items():
            decisions[mode] = int(
                np.count_nonzero(
                    ((reference[key] >= cut[key]) != (obs >= cut[key]))
                    & (rows["x"] >= 0)
                )
            )
        diffs[key] = dict(
            max_abs=float(np.max(np.abs(reference[key] - obs))), changed=decisions
        )
    full = []
    for k in range(200):
        view, _ = make(
            6190000 + k, "pick", ("gravel", "holes", "glare", "steep")[k % 4]
        )
        start = time.perf_counter_ns()
        net.inspect(view)
        full.append((time.perf_counter_ns() - start) * 1e-6)
    report = dict(
        scope="synthetic",
        backend="opencv_cpu",
        opencv=cv.__version__,
        onnx=onnx.__version__,
        numpy=np.__version__,
        torch=torch.__version__,
        discrepancy=diffs,
        three_models=distribution(times),
        full_proposal_and_inference=distribution(full),
    )
    (out / "parity.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(report, allow_nan=False))
    if any(sum(d["changed"].values()) for d in diffs.values()):
        raise SystemExit("conversion changed a decision")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "config", "test", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(3)
    build(args.models, args.config, args.out)
    verify(args.test, args.models, args.out)
