"""Price one four-frame request and compare the stored video representations.

Two checks are separate. Numeric agreement uses every matched feature vector
in the development table. A local device measurement uses a fresh model call
per request and materializes the result on the host before stopping the clock.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
from rover_replay.records import canonical, digest, parse
from . import corpus, frozen, assessment

KEYS = ("appearance", "temporal_difference", "lateral_difference")


def compare(reference, other):
    expected = (len(reference), frozen.POOLS, frozen.WIDTH)
    if not len(reference) or any(
        x.shape != expected or x.dtype.kind != "f" or not np.isfinite(x).all()
        for x in (reference, other)
    ):
        raise ValueError("matched finite video features required")
    result = {}
    for i, k in enumerate(KEYS):
        a = reference[:, i].astype(float)
        b = other[:, i].astype(float)
        denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        valid = denom > 1e-12
        values = np.sum(a[valid] * b[valid], axis=1) / denom[valid]
        result[k] = dict(
            rows=len(a),
            undefined=int((~valid).sum()),
            cosine=assessment.stats(values),
            minimum=float(values.min()) if len(values) else None,
            max_abs=float(np.max(abs(a - b))),
            rmse=float(np.mean((a - b) ** 2) ** 0.5),
        )
    return result


def audit(source, reference, alternative):
    table = []
    for root, precision in ((reference, "fp32"), (alternative, "bf16")):
        x, identity = frozen.read(source, root, "dev")
        setup = parse((root / "dev/recipe.json").read_bytes())
        if (
            setup["precision"] != precision
            or setup["batch"] != 16
            or setup["device"] != "cuda"
            or setup["crop"]
            or len(x) != corpus.COUNTS["dev"]
        ):
            raise ValueError("original full-frame comparison required")
        table.append((x, setup, identity))
    a, b = table
    if {k: v for k, v in a[1].items() if k != "precision"} != {
        k: v for k, v in b[1].items() if k != "precision"
    }:
        raise ValueError("unmatched preprocessing")
    return dict(
        version="frozen-archive-1",
        fp32=a[2],
        bf16=b[2],
        source=a[1]["source"],
        agreement=compare(a[0], b[0]),
    ), a[0]


def measure(source, folder, ref, *, device, precision):
    import torch

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    cfg, items, key = corpus.catalog(source, "dev")
    if cfg["groups"] != 1024 or len(items) != 32:
        raise ValueError("original development population required")
    clips = []
    index = []
    for e in items:
        x = corpus.read(source, "dev", e, keys=("video",))["video"]
        clips.extend((x[0], x[-1]))
        index.extend((e["first"], e["first"] + len(x) - 1))
    start = perf_counter()
    model = frozen.load_model(folder, device)
    load = perf_counter() - start

    def one(clip):
        return frozen.encode(model, clip[None], device=device, precision=precision)

    for x in clips[:4]:
        one(x)
    elapsed = []
    results = []
    for x in clips:
        begin = perf_counter()
        feature = one(x)
        elapsed.append((perf_counter() - begin) * 1000)
        # Match the cache's final storage type without timing disk writes.
        results.append(feature.astype("<f2"))
    output = np.concatenate(results)
    return dict(
        version="frozen-latency-1",
        device=device,
        precision=precision,
        torch=str(torch.__version__),
        groups=len(clips),
        source=key,
        features=digest(output.tobytes()),
        parameters=sum(x.numel() for x in model.parameters()),
        comparison=compare(ref[index], output),
        load_seconds=load,
        latency_ms=assessment.stats(elapsed),
        per_call_ms=elapsed,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("fp32", type=Path)
    p.add_argument("bf16", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--timing", type=Path)
    p.add_argument("--device", choices=("mps", "cpu", "cuda"), default="cpu")
    p.add_argument("--precision", choices=("fp16", "fp32", "bf16"), default="fp32")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if (a.model is None) != (a.timing is None):
        p.error("supply both model and timing")
    info, x = audit(a.source, a.fp32, a.bf16)
    data = canonical(info)
    corpus.write_once(a.output, data, a.verify)
    print(digest(data), flush=True)
    if a.model:
        result = measure(a.source, a.model, x, device=a.device, precision=a.precision)
        corpus.write_once(a.timing, canonical(result), False)
        print(result["latency_ms"])


if __name__ == "__main__":
    main()
