"""Support imagery for a pixel-level guard on a frozen grasp proposal."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import cv2 as cv

from .proposal import D, propose
from .scene import DISTORTIONS, make, calibration
from .center import recenter


N = 32
SPLITS = {"fit": (6153000, 1200), "tune": (6353000, 360), "test": (6553000, 650)}


def crop(view, rig, pixel):
    """Measured RGB, local contrast, height above a calibrated plane, support."""
    x, y = pixel
    if not N // 2 <= x <= 160 - N // 2 or not N // 2 <= y <= 160 - N // 2:
        raise ValueError("border")
    region = np.s_[y - N // 2 : y + N // 2, x - N // 2 : x + N // 2]
    z = view.depth[region]
    rgb = view.rgb[region].astype(np.float32)
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    difference = gray - cv.GaussianBlur(gray, (9, 9), 2.4)
    valid = np.isfinite(z) & (z > 0.2) & (z < 2.0)
    xyz = (
        D[region]
        * [1 / view.focal, 1 / view.focal, 1]
        * np.where(valid, z, 0.0)[:, :, None]
    )
    height = rig.table_point(xyz)[:, :, 2]
    normalized = np.where(valid, 127.5 + (height - 0.032) * 3200.0, 127.5)
    values = np.stack(
        [*rgb.transpose(2, 0, 1), 127.5 + 3.0 * difference, normalized, 255 * valid]
    )
    return np.rint(np.clip(values, 0, 255)).astype(np.uint8)


def training_example(job):
    seed, style, index, cover = job
    cv.setNumThreads(1)
    view, truth = make(seed, "pick", style, index, cover=cover)
    rig = calibration(seed, style, index)
    candidate = propose(view)
    center = recenter(view, candidate)
    pixel = center.pixel or candidate.pixel
    if pixel is None:
        return None
    try:
        patch = crop(view, rig, pixel)
    except ValueError:
        return None
    x, y = pixel
    # Generate training labels only after extracting the measured features.
    label = truth.grip[y - N // 2 : y + N // 2, x - N // 2 : x + N // 2].astype(
        np.uint8
    )
    return patch, label, (seed, index, int(cover), int(center.pixel is not None))


def schedule(split):
    base, n = SPLITS[split]
    for j, style in enumerate(DISTORTIONS):
        for i in range(n):
            seed = base + 10000 * j + i
            yield seed, style, i % 3, bool((i // 3) % 2)


def build(split, path, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [
            r
            for r in pool.map(training_example, schedule(split), chunksize=12)
            if r is not None
        ]
    data, mask, index = map(np.stack, zip(*rows))
    with path.open("xb") as f:
        np.savez(f, x=data, mask=mask, index=index, split=split)
    print(split, len(rows), int(mask[:, N // 2, N // 2].sum()))


class Surface:
    def __init__(self, folder):
        import json
        import hashlib

        manifest = json.loads((folder / "surface.json").read_bytes())
        raw = (folder / "surface.onnx").read_bytes()
        if (
            manifest["format"] != "surface-v1"
            or manifest["sha256"] != hashlib.sha256(raw).hexdigest()
            or not np.isfinite(manifest["cutoff"])
        ):
            raise ValueError("invalid surface model")
        self.cutoff = manifest["cutoff"]
        self.model = cv.dnn.readNetFromONNX(np.frombuffer(raw, np.uint8))
        self.model.setPreferableTarget(cv.dnn.DNN_TARGET_CPU)

    def field(self, patch):
        if patch.shape != (6, N, N) or patch.dtype != np.uint8:
            raise ValueError("invalid patch")
        self.model.setInput(patch[None].astype(np.float32) / 127.5 - 1.0)
        mask = self.model.forward()
        if mask.shape != (1, 1, N, N) or not np.isfinite(mask).all():
            raise ValueError("invalid surface score")
        return mask[0, 0]

    def score(self, patch):
        return float(self.field(patch)[N // 2, N // 2])

    def inspect(self, view, rig, pixel):
        return self.score(crop(view, rig, pixel)) >= self.cutoff


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=SPLITS)
    p.add_argument("path", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    if not 1 <= args.workers <= 12:
        p.error("worker count")
    build(args.split, args.path, args.workers)


if __name__ == "__main__":
    main()
