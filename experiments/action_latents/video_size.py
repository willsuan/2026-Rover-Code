"""Post-selection transfer check on development clips at a different patch scale.

Keep the camera field, four historical frames, encoder weights, pooling rule,
motion network and the set of candidate actions. Vary only image scale. Store
the single-request timing outside the immutable features. Never use a modified
grid as an official full-precision feature cache.
"""

from __future__ import annotations
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
from rover_replay.records import canonical, digest
from . import assessment, corpus, frozen, video_audit

SIDES = (256, 192, 128, 96, 64)


def grid(side):
    if type(side) is not int or side not in SIDES:
        raise ValueError("unknown patch grid")
    return side // 16


def prepare(clip, side, device):
    import torch
    from torch.nn import functional as F

    grid(side)
    if clip.dtype != np.uint8 or clip.shape != (4, 60, 96, 3):
        raise ValueError("one full four-frame history required")
    x = torch.as_tensor(clip, device=device).float().permute(0, 3, 1, 2) / 255
    x = F.interpolate(x, size=(side, side), mode="bilinear", align_corners=False)
    mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return ((x - mean) / std)[None].contiguous()


def pool_one(tokens, side):
    import torch

    n = grid(side)
    if tokens.shape != (1, 2 * n * n, frozen.WIDTH):
        raise ValueError("wrong patch count for scale")
    z = tokens.float().reshape(2, n, n, frozen.WIDTH)
    return torch.stack(
        (
            z.mean((0, 1, 2)),
            (z[1] - z[0]).mean((0, 1)),
            (z[:, :, : n // 2] - z[:, :, n // 2 :]).mean((0, 1, 2)),
        )
    )


def set_grid(model, side):
    # Rotary positions use the number of patches per *row*. Passing a smaller
    # tensor without changing this value mixes time and space coordinates.
    n = grid(side)
    layers = model.encoder.layer
    if (
        model.config.patch_size != 16
        or model.config.tubelet_size != 2
        or len(layers) != 24
        or any(type(m.attention).__name__ != "VJEPA2RopeAttention" for m in layers)
    ):
        raise ValueError("requires the checked 24-layer rotary encoder")
    for layer in layers:
        layer.attention.grid_size = n


def features(model, clip, side, device):
    import torch

    with torch.inference_mode():
        frame = prepare(clip, side, device)
        tokens = model.get_vision_features(pixel_values_videos=frame)
        return pool_one(tokens, side).cpu().numpy()


def measure(source, model, side, device):
    set_grid(model, side)
    settings, entries, key = corpus.catalog(source, "dev")
    if settings["groups"] != 1024:
        raise ValueError("need all development starts")
    times = []
    values = []
    for e in entries:
        if e["first"] != len(values):
            raise ValueError("incomplete development history")
        clips = corpus.read(source, "dev", e, keys=("video",))["video"]
        if not values:
            for clip in clips[:4]:
                features(model, clip, side, device)
        for clip in clips:
            tick = perf_counter()
            value = features(model, clip, side, device)
            times.append((perf_counter() - tick) * 1000)
            values.append(value)
        if len(values) % 256 == 0:
            print(side, len(values), round(float(np.median(times)), 2), flush=True)
    x = np.stack(values)
    if len(x) != 1024 or not np.isfinite(x).all() or abs(x).max() > 65000:
        raise ValueError("bad encoder output")
    return x.astype("<f2"), key, times


def main():
    import torch
    import transformers

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("fp32", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--sides", nargs="+", type=int, choices=SIDES, default=SIDES)
    p.add_argument("--device", choices=("mps", "cuda"), default="mps")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--timing", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    if len(set(args.sides)) != len(args.sides):
        p.error("duplicate scales")
    ref, identity = frozen.read(args.source, args.fp32, "dev")
    model = frozen.load_model(args.model, args.device).half()
    timing = {}
    for side in args.sides:
        x, key, times = measure(args.source, model, side, args.device)
        record = dict(
            version="dev-grid-1",
            side=side,
            source=key,
            reference=identity,
            revision=frozen.REVISION,
            precision="fp16-weights",
            torch=str(torch.__version__),
            transformers=str(transformers.__version__),
            device=args.device,
            features=digest(x.tobytes()),
            similarity=video_audit.compare(ref, x),
        )
        base = args.out / str(side)
        corpus.write_once(base / "vectors.f16", x.tobytes(), args.verify)
        corpus.write_once(base / "identity.json", canonical(record), args.verify)
        timing[str(side)] = dict(
            latency_ms=assessment.stats(times),
            per_call_ms=times,
            features=record["features"],
        )
        print(side, record["features"], timing[str(side)]["latency_ms"], flush=True)
    if args.timing:
        corpus.write_once(args.timing, canonical(timing), False)


if __name__ == "__main__":
    main()
