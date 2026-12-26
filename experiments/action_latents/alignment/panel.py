"""Paired surface comparisons on one complete observation block at a time."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from . import archive, compare, surface
from .. import corpus

CLEAN = ("clean", "other_depth", "other_rgb", "whole", "nearest")
CHANGES = ("flip_rgb", "flip_depth", "gain", "center", "blank_rgb", "blank_depth")
SELECTED = "paired_score"


def change(rgb, depth, name):
    if name == "clean":
        return rgb, depth
    if name == "flip_rgb":
        return rgb[:, :, ::-1].copy(), depth
    if name == "flip_depth":
        return rgb, depth[:, :, ::-1].copy()
    if name == "gain":
        return np.clip(np.rint(rgb.astype(float) * 1.15 + 8), 0, 255).astype(
            "u1"
        ), depth
    if name == "center":
        x = rgb.copy()
        y = depth.copy()
        x[:, :, 24:72] = 0
        y[:, :, 48:144] = 0
        return x, y
    if name == "blank_rgb":
        return np.zeros_like(rgb), depth
    if name == "blank_depth":
        return rgb, np.zeros_like(depth)
    raise ValueError("unexpected camera condition")


def nearest(terrain):
    """Nearest other stereo map on common support. Ties prefer smaller index."""
    n = len(terrain.raised)
    if n < 2 or not terrain.usable.all():
        raise ValueError("need complete stereo block")
    x = terrain.raised.reshape(n, -1).astype(float)
    w = terrain.support.reshape(n, -1).astype(float)
    error = (w * x * x) @ w.T
    distance = error + error.T - 2 * (w * x) @ (w * x).T
    shared = w @ w.T
    if np.any(shared <= 0):
        raise ValueError("no overlap")
    distance /= shared
    np.fill_diagonal(distance, np.inf)
    return distance.argmin(1)


def project(rgb, depth, weights, *, prior=None):
    if len(rgb) != len(depth) or set(weights) != set(archive.NAMES):
        raise ValueError("map alignment inputs")
    z = surface.soften(surface.project(depth))
    if prior is None:
        x, ok = compare.pixels(rgb)
        readings = {"saliency": compare.saliency(x)}
        for name in archive.NAMES:
            readings[name] = archive.infer(x, weights[name])
    else:
        readings, ok = prior.predictions, prior.rgb_ok
    return archive.Projection(readings, ok, z)


def observe(rgb, depth, weights, *, expanded):
    if len(rgb) != corpus.SHARD:
        raise ValueError("requires a whole block of contemporaneous pairs")
    idx = np.arange(corpus.SHARD)
    other = np.roll(idx, 1)
    primary = project(rgb, depth, weights)
    visible = (primary.terrain.raised * primary.terrain.support).sum((1, 2)) >= 2
    tables = {}

    def add(name, item, i, j):
        values, valid = item.evaluate(i, j, weights)
        tables[name] = dict(
            **values,
            supported=valid,
            structure=visible[i].astype("u1") + visible[j].astype("u1"),
            donor=j.astype("u1"),
            rgb=i.astype("u1"),
        )

    add("clean", primary, idx, idx)
    if not expanded:
        return tables
    add("other_depth", primary, idx, other)
    add("other_rgb", primary, other, idx)
    add("whole", primary, other, other)
    add("nearest", primary, idx, nearest(primary.terrain))
    for name in CHANGES:
        x, y = change(rgb, depth, name)
        updated = project(x, y, weights, prior=primary if x is rgb else None)
        add(name, updated, idx, idx)
    return tables


@dataclass(frozen=True)
class Collection:
    views: dict
    moving: np.ndarray
    identity: str

    def check(self, expanded):
        count = len(self.moving)
        if (
            count < corpus.SHARD
            or count % corpus.SHARD
            or self.moving.shape != (count,)
            or self.moving.dtype != bool
        ):
            raise ValueError("invalid observation count")
        expected = set(CLEAN + CHANGES) if expanded else {"clean"}
        if set(self.views) != expected:
            raise ValueError("incomplete exposure cases")
        for name, data in self.views.items():
            if set(data) != set(archive.METHODS) | {
                "supported",
                "structure",
                "donor",
                "rgb",
            } or any(
                x.shape != (count,) or not np.isfinite(x).all() for x in data.values()
            ):
                raise ValueError("mismatched sensor rows")
            if data["supported"].dtype != bool or np.any(data["structure"] > 2):
                raise ValueError("invalid state")
            if name == "whole":
                for key in (*archive.METHODS, "supported"):
                    expected = np.roll(
                        self.views["clean"][key].reshape(-1, corpus.SHARD), 1, axis=1
                    )
                    if not np.array_equal(data[key], expected.ravel()):
                        raise ValueError("whole pair permutation changed a score")
        return self


def gather(root, part, models, *, pilot=False):
    if (
        part not in ("dev", "calibration", "test", "geometry", "lag_grip")
        or pilot
        and part != "dev"
    ):
        raise ValueError("unregistered split")
    cfg, entries, sha = corpus.catalog(root, part)
    if cfg != corpus.recipe(part, 128 if pilot else corpus.COUNTS[part]):
        raise ValueError("wrong sensor records")
    expanded = part != "calibration"
    tables = []
    for e in entries:
        data = corpus.read(root, part, e, keys=("video", "disparity"))
        tables.append(
            observe(data["video"][:, -1], data["disparity"], models, expanded=expanded)
        )
    views = {
        k: {t: np.concatenate([b[k][t] for b in tables]) for t in tables[0][k]}
        for k in tables[0]
    }
    moving = np.concatenate(
        [
            np.any(corpus.read(root, part, e, keys=("past",))["past"] != 0, axis=(1, 2))
            for e in entries
        ]
    )
    return Collection(views, moving, sha).check(expanded)
