"""Frozen V-JEPA 2 ViT-L features for simulated history clips only.

Load a checked local safetensors file. Never execute downloaded Python. Four
genuine history frames cover the last 1.5 seconds at a 2 Hz spacing. This
tests a frozen encoder under a short, low-resolution input shift. It is neither
the V-JEPA 2-AC action predictor nor a replacement for measured stereo.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import time
import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from . import corpus

REVISION = "b3c1679b7c34d3255ef3547f27c7b226aefab26f"
EXPECTED = {
    "model.safetensors": "25466aef85727d16546c6cf8c99f12fcfad9cbca8225d45f23685e2e025b786b",
    "config.json": "3dec96fe962e94e569182d3a7b9ef0dd74b6b8c89c337a428e43e10d593e70c9",
    "video_preprocessor_config.json": "d2fab4418fc0390b62c4cd72ade56908a7929f80c62288adbe10dd8d23421227",
}
WIDTH = 1024
POOLS = 3


def check_files(root):
    for name, expected in EXPECTED.items():
        with (root / name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError("checkpoint mismatch " + name)


def preprocess(clips, *, device, crop=False):
    import torch
    from torch.nn import functional as F

    if clips.dtype != np.uint8 or clips.ndim != 5 or clips.shape[1:] != (4, 60, 96, 3):
        raise ValueError("history clips")
    # The field-preserving setting keeps both lateral tracks. Center crop
    # follows the nominal 292-short-edge / 256-center geometry instead.
    x = (
        torch.as_tensor(clips, device=device).float().flatten(0, 1).permute(0, 3, 1, 2)
        / 255
    )
    size = (292, 467) if crop else (256, 256)
    x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
    if crop:
        x = x[:, :, 18:274, 105:361]
    mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return ((x - mean) / std).reshape(len(clips), 4, 3, 256, 256).contiguous()


def pool(features):
    """Retain global appearance and two signed contrasts, no trained adapter."""
    import torch

    if features.ndim != 3 or tuple(features.shape[1:]) != (512, WIDTH):
        raise ValueError("expected two time slices with 16 by 16 patches")
    x = features.float().reshape(-1, 2, 16, 16, WIDTH)
    return torch.stack(
        (
            x.mean((1, 2, 3)),
            (x[:, 1] - x[:, 0]).mean((1, 2)),
            (x[:, :, :, :8] - x[:, :, :, 8:]).mean((1, 2, 3)),
        ),
        1,
    )


def load_model(folder, device):
    check_files(folder)
    from transformers import VJEPA2Model

    model, info = VJEPA2Model.from_pretrained(
        folder,
        use_safetensors=True,
        local_files_only=True,
        trust_remote_code=False,
        output_loading_info=True,
    )
    if any(
        info[k]
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError("unexpected checkpoint layout")
    return model.to(device).eval().requires_grad_(False)


def encode(model, clips, *, device, precision, crop=False):
    import torch

    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[
        precision
    ]
    with torch.inference_mode():
        x = preprocess(clips, device=device, crop=crop)
        with torch.autocast(device, dtype=dtype, enabled=precision != "fp32"):
            result = model.get_vision_features(pixel_values_videos=x)
        value = pool(result).cpu().numpy()
    if not np.isfinite(value).all() or np.max(abs(value)) > 65000:
        raise ValueError("invalid video features")
    return value


def agreement(model, clips, *, device, precision, crop=False):
    """Compare mixed precision on the same device against full precision."""

    def run(dtype):
        return encode(model, clips, device=device, precision=dtype, crop=crop).astype(
            float
        )

    a, b = run("fp32"), run(precision)
    norms = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    cosine = np.divide(
        (a * b).sum(-1), norms, out=np.ones_like(norms), where=norms > 1e-10
    )
    return dict(
        max_abs=float(abs(a - b).max()),
        rmse=float(np.mean((a - b) ** 2) ** 0.5),
        min_cosine=cosine.min(axis=0).tolist(),
        zero_vectors=(norms <= 1e-10).sum(axis=0).tolist(),
    )


def extract(source, dst, part, model, *, device, precision, batch, crop=False):
    import torch
    import transformers

    if not 1 <= batch <= 32:
        raise ValueError("batch size")
    cfg, entries, signature = corpus.catalog(source, part)
    folder = dst / part
    recipe = dict(
        revision=REVISION,
        checkpoint=EXPECTED,
        source=signature,
        groups=cfg["groups"],
        part=part,
        crop=crop,
        batch=batch,
        precision=precision,
        device=device,
        encoder=digest(Path(__file__).read_bytes()),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
    )
    seal(folder / "recipe.json", canonical(recipe))
    records, durations = [], []
    start = time.perf_counter()
    probe = None
    for j, entry in enumerate(entries):
        # Only the pre-decision image key is decompressed.
        clips = corpus.read(source, part, entry, keys=("video",))["video"]
        options = dict(device=device, precision=precision, crop=crop)
        if probe is None:
            probe = agreement(model, clips[:2], **options)
            print(part, "numerical check", probe, flush=True)
        rows = []
        for i in range(0, len(clips), batch):
            t = time.perf_counter()
            rows.append(encode(model, clips[i : i + batch], **options))
            durations.append(time.perf_counter() - t)
        blob = corpus.encode({"frozen": np.concatenate(rows).astype("<f2")})
        seal(corpus.artifact(dst, part, entry["first"]), blob)
        records.append(
            dict(first=entry["first"], count=len(clips), sha256=digest(blob))
        )
        if (j + 1) % 16 == 0:
            print(
                part,
                j + 1,
                len(entries),
                round(time.perf_counter() - start, 2),
                flush=True,
            )
    manifest = canonical(dict(recipe=recipe, shards=records))
    seal(folder / "manifest.json", manifest)
    wall = time.perf_counter() - start
    return dict(
        sha256=digest(manifest),
        part=part,
        groups=cfg["groups"],
        seconds=wall,
        inference_s=sum(durations),
        batch_p50_s=float(np.median(durations)),
        batch_p95_s=float(np.quantile(durations, 0.95)),
        agreement=probe,
        peak_device_bytes=torch.cuda.max_memory_allocated()
        if device == "cuda"
        else None,
    )


def read(source, dst, part):
    cfg, entries, signature = corpus.catalog(source, part)
    raw = (dst / part / "manifest.json").read_bytes()
    data = parse(raw)
    recipe = data["recipe"]
    if (
        canonical(data) != raw
        or (dst / part / "recipe.json").read_bytes() != canonical(recipe)
        or recipe["revision"] != REVISION
        or recipe["checkpoint"] != EXPECTED
        or recipe["source"] != signature
        or recipe["part"] != part
        or recipe["groups"] != cfg["groups"]
        or recipe["encoder"] != digest(Path(__file__).read_bytes())
    ):
        raise ValueError("wrong frozen feature source")
    result = []
    import io

    for e, f in zip(entries, data["shards"], strict=True):
        blob = corpus.artifact(dst, part, e["first"]).read_bytes()
        if (
            f["first"] != e["first"]
            or f["count"] != e["count"]
            or f["sha256"] != digest(blob)
        ):
            raise ValueError("incorrect feature order or bytes")
        with np.load(io.BytesIO(blob), allow_pickle=False) as z:
            a = z["frozen"]
            if (
                a.shape != (e["count"], POOLS, WIDTH)
                or a.dtype != np.float16
                or not np.isfinite(a).all()
            ):
                raise ValueError("video feature layout")
            result.append(a)
    return np.concatenate(result), digest(raw)


def main():
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "weights", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("parts", choices=tuple(corpus.COUNTS), nargs="+")
    p.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    p.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="fp32")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--center-crop", action="store_true")
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    start = time.perf_counter()
    model = load_model(a.weights, a.device)
    hardware = torch.cuda.get_device_name(0) if a.device == "cuda" else a.device
    info = dict(
        hardware=hardware,
        load_seconds=time.perf_counter() - start,
        parameters=sum(x.numel() for x in model.parameters()),
        parts=[],
    )
    print(info, flush=True)
    for part in a.parts:
        score = extract(
            a.source,
            a.out,
            part,
            model,
            device=a.device,
            precision=a.precision,
            batch=a.batch,
            crop=a.center_crop,
        )
        read(a.source, a.out, part)
        info["parts"].append(score)
        print(score, flush=True)
    if a.report is not None:
        seal(a.report, canonical(info))


if __name__ == "__main__":
    main()
