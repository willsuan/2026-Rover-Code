"""Sample the frozen single-survey network without changing the measured mask."""

from __future__ import annotations
from pathlib import Path

import numpy as np
from contact_study.evidence import stencil
from single_survey import model, project
from .. import cache, corpus

SURVEY = "72f6642865df7c8a0e22592408c468f20c882bf73cf1471ed6d02f80b8cce000"
DIM = (7, 20, 2, 42)


def reader():
    system = model.Model.load(Path(__file__).with_name("rays"), "rays")
    if system.identity != SURVEY:
        raise ValueError("changed one-view surface model")
    return system


def query(system, disparities, paths):
    """Return inferred height and rise probability in the two existing link strips."""
    n = len(disparities)
    if (
        system.identity != SURVEY
        or paths.shape != (n, 7, 20, 3)
        or n < 1
        or n > 32
        or not np.isfinite(paths).all()
    ):
        raise ValueError("one surface and seven predicted paths per start")
    patches = [project.patch(d) for d in disparities]
    observed = np.array([p.preview.plane is not None for p in patches], bool)
    maps = system.batch(np.stack([p.channels for p in patches]), observed)
    result = np.empty((n, *DIM), dtype="<f2")
    for i, (ok, path) in enumerate(zip(observed, paths, strict=True)):
        if not ok:
            result[i].fill(0)
            continue
        # Constant weights only interpolate the inferred field. They are
        # discarded here and never used as measured support or coverage.
        ones = np.ones_like(maps.height[i])
        data = []
        for field in (maps.height[i] * 10, maps.risk[i]):
            sampled, _ = stencil(np.stack((field, ones)), path)
            data.append(sampled[..., 0].reshape(7, 20, 2, -1))
        result[i] = np.concatenate(data, -1)
    if not np.isfinite(result).all() or result.min() < -1e-6 or result.max() > 2.001:
        raise ValueError("invalid surface estimates")
    return result


def collect(root, part, fault):
    if fault not in ("clean", "masked", "blank", "wrong_view", "gyro_bias"):
        raise ValueError("wheel histories required")
    source = root / "source"
    config, entries, origin = corpus.catalog(source, part)
    rows, identity = cache.read(source, root / "observations", part, fault)
    system = reader()
    out = np.empty((config["groups"], *DIM), np.float16)
    for e in entries:
        raw = cache.intervene(corpus.read(source, part, e, keys=corpus.OBS), fault)
        i = e["first"]
        idx = slice(i, i + e["count"])
        if not np.array_equal(raw["plans"], rows["plans"][idx]):
            raise ValueError("reordered controls")
        out[idx] = query(system, raw["disparity"], rows["adaptive"][idx])
    return out, dict(source=origin, observations=identity)
