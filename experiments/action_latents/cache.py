"""Bind a causal feature table to an exact source and optional sensor fault.

The extractor decompresses only input keys. It can run before reference
outcomes are made available. The separate learner joins labels by digest.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import time
import numpy as np

from rover_replay.records import canonical, digest, natural, parse
from . import corpus
from .observe import REFERENCE, Reader

FAULTS = ("clean", "no_wheels", "masked", "blank", "wrong_view", "gyro_bias")
LAYOUT = {
    "camera": ("u1", (4, 15, 24, 3)),
    "history": ("<f4", (20, 9)),
    "terrain": ("<f4", (3, 12, 13)),
    "timeline": ("<f2", (7, 20, 2, 50)),
    "plans": ("<f4", (7, 20, 2)),
    "rigid": ("<f4", (7, 20, 3)),
    "adaptive": ("<f4", (7, 20, 3)),
    "paired": ("<f4", (7, 20, 3)),
    "slip_prior": ("<f4", (7, 20)),
    "tilt_prior": ("<f4", (7, 20)),
    "support": ("?", (7,)),
    "link": ("<f4", (7,)),
    "risk": ("<f8", (7,)),
}


def setting(part, fault):
    if part not in corpus.COUNTS or fault not in FAULTS:
        raise ValueError("unknown input setting")
    return part + "-" + fault


def scene_indices(count, fault):
    """One fixed mismatch per start, entirely within the same source shard."""
    if fault not in FAULTS:
        raise ValueError("sensor fault")
    if fault == "wrong_view" and count < 2:
        raise ValueError("wrong-view control requires two scenes")
    return np.roll(np.arange(count), 1 if fault == "wrong_view" else 0)


def intervene(inputs, fault):
    """No outcome columns or modified commands. Timestamp labels never change."""
    if set(inputs) != set(corpus.OBS) - (
        {"encoder"} if fault == "no_wheels" else set()
    ):
        raise ValueError("pre-decision fields required")
    obs = inputs.copy()
    idx = scene_indices(len(obs["past"]), fault)
    if fault in ("masked", "blank"):
        for key in ("disparity", "video"):
            x = obs[key].copy()
            width = x.shape[2] if key == "disparity" else x.shape[3]
            a, b = (width // 4, 3 * width // 4) if fault == "masked" else (0, width)
            if key == "disparity":
                x[:, :, a:b] = 0
            else:
                x[:, :, :, a:b, :] = 0
            obs[key] = x
    elif fault == "wrong_view":
        obs["disparity"] = obs["disparity"][idx]
        obs["video"] = obs["video"][idx]
    elif fault == "gyro_bias":
        obs["gyro"] = obs["gyro"] + np.float32(0.08)
    return obs


def unpack(blob, count):
    if len(blob) > 4_000_000:
        raise ValueError("cache size")
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        if sorted(z.files) != sorted(LAYOUT):
            raise ValueError("cache keys")
        batch = dict(z)
    for k, (dtype, shape) in LAYOUT.items():
        a = batch[k]
        if (
            a.shape != (count, *shape)
            or a.dtype != np.dtype(dtype)
            or not np.isfinite(a).all()
        ):
            raise ValueError("cached field " + k)
    if (
        np.max(abs(batch["timeline"])) > 10
        or np.max(abs(batch["plans"])) > 1.2
        or np.max(batch["risk"]) > 1
        or np.min(batch["risk"]) < 0
    ):
        raise ValueError("cached observation range")
    return batch


def project(root, part, entry, reader, fault):
    keys = [k for k in corpus.OBS if k != "encoder" or fault != "no_wheels"]
    group = intervene(corpus.read(root, part, entry, keys=keys), fault)
    rows = [
        reader.inspect(**{k: v[i] for k, v in group.items()})
        for i in range(entry["count"])
    ]
    blob = corpus.encode({k: np.stack([row[k] for row in rows]) for k in LAYOUT})
    unpack(blob, len(rows))
    return blob


def recipe(part, signature, groups, fault, native):
    folder = Path(__file__).resolve().parent
    return dict(
        version="latent-observer-1",
        part=part,
        source=signature,
        groups=groups,
        native=native,
        fault=fault,
        references=list(REFERENCE),
        files={
            name: digest((folder / name).read_bytes())
            for name in ("observe.py", "cache.py")
        },
    )


def prepare(
    source,
    reference,
    dest,
    part,
    fault="clean",
    *,
    workers=1,
    native=True,
    verify=False,
    report=None,
):
    natural(workers, 1, 16)
    name = setting(part, fault)
    cfg, entries, signature = corpus.catalog(source, part)
    info = recipe(part, signature, cfg["groups"], fault, native)
    origin = dest / name
    corpus.write_once(origin / "recipe.json", canonical(info), verify)
    started = time.perf_counter()

    # One reader per block. The native preview owns per-frame buffers.
    def evaluate(entry):
        reader = Reader.load(reference, native=native)
        blob = project(source, part, entry, reader, fault)
        first = entry["first"]
        corpus.write_once(corpus.artifact(dest, name, first), blob, verify)
        return dict(first=first, count=entry["count"], sha256=digest(blob))

    files = []
    with ThreadPoolExecutor(workers) as pool:
        for i, record in enumerate(pool.map(evaluate, entries)):
            files.append(record)
            if report and (i + 1) % 8 == 0:
                report(
                    name, i + 1, len(entries), round(time.perf_counter() - started, 2)
                )
    manifest = canonical(dict(recipe=info, shards=files))
    corpus.write_once(origin / "manifest.json", manifest, verify)
    return digest(manifest)


def read(source, dest, part, fault="clean"):
    name = setting(part, fault)
    cfg, entries, signature = corpus.catalog(source, part)
    folder = dest / name
    raw = (folder / "manifest.json").read_bytes()
    data = parse(raw)
    info = data["recipe"]
    expected = recipe(part, signature, cfg["groups"], fault, info["native"])
    if (
        canonical(data) != raw
        or info != expected
        or type(info["native"]) is not bool
        or (folder / "recipe.json").read_bytes() != canonical(expected)
    ):
        raise ValueError("incompatible observer")
    result = {
        k: np.empty((cfg["groups"], *shape), dtype=dtype)
        for k, (dtype, shape) in LAYOUT.items()
    }
    for e, f in zip(entries, data["shards"], strict=True):
        i, n = e["first"], e["count"]
        blob = corpus.artifact(dest, name, i).read_bytes()
        if f != dict(first=i, count=n, sha256=digest(blob)):
            raise ValueError("observation order or hash")
        for k, a in unpack(blob, n).items():
            result[k][i : i + n] = a
    return result, digest(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "reference", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("parts", choices=tuple(corpus.COUNTS), nargs="+")
    p.add_argument("--faults", nargs="+", choices=FAULTS, default=["clean"])
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--numpy", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    for part in a.parts:
        for fault in a.faults:
            print(
                part,
                fault,
                prepare(
                    a.source,
                    a.reference,
                    a.dest,
                    part,
                    fault,
                    workers=a.workers,
                    native=not a.numpy,
                    verify=a.verify,
                    report=lambda *args: print(*args, flush=True),
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
