"""Prepare causal inputs first. Join targets from separately checked shards."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
from torch.nn import functional as F

from .. import cache, corpus
from . import projection

PATH_KEYS = ("plans", "paired", "rigid", "slip_prior", "tilt_prior")
FIELDS = ("camera", "history", "terrain", *PATH_KEYS)
METHODS = ("last", "rows", "rigid", "warp", "blend")
CHUNK = 32


@dataclass(frozen=True)
class Views:
    observed: dict[str, torch.Tensor]
    targets: torch.Tensor
    hashes: dict
    part: str
    fault: str

    def __len__(self):
        return len(self.targets)

    def batch(self, indices):
        return {k: v[indices] for k, v in self.observed.items()}, self.targets[indices]


def tiles(clip):
    """A 3x3 cell at all four times in one 108-dimensional vector."""
    if clip.shape[-4:] != (4, 15, 24, 3):
        raise ValueError("clip dimensions")
    return (
        clip.unflatten(-3, (5, 3))
        .unflatten(-2, (8, 3))
        .movedim((-6, -4), (-4, -3))
        .flatten(-4)
        .flatten(-3, -2)
    )


def raster(grid):
    if grid.shape[-2:] != (40, 108):
        raise ValueError("expected packed tiles")
    return (
        grid.unflatten(-1, (4, 3, 3, 3))
        .unflatten(-5, (5, 8))
        .movedim((-4, -3), (-6, -4))
        .flatten(-5, -4)
        .flatten(-3, -2)
    )


def inputs(observations, raw, *, controls):
    if set(observations) != set(FIELDS) or set(raw) not in (
        set(corpus.OBS),
        set(corpus.OBS) - {"encoder"},
    ):
        raise ValueError("observation boundary")
    view = raw["video"][:, -1]

    def tensor(v):
        return torch.as_tensor(v, dtype=torch.float32)

    n = len(view)
    if not np.array_equal(observations["plans"], raw["plans"]):
        raise ValueError("mismatched proposal sets")
    camera = tensor(observations["camera"])
    pooled = np.rint(raw["video"].reshape(n, 4, 15, 4, 24, 4, 3).mean((3, 5)))
    if not np.array_equal(pooled, observations["camera"]):
        raise ValueError("mismatched camera history")
    ground = projection.plane(raw["disparity"])
    rows = tensor(projection.observed_rows(view))[:, None, None, :, None, :]
    # Estimate local texture contrast without knowing a future image.
    mono = tensor(view).mean(-1)
    diff = mono.diff(dim=-1)
    present = mono > 0
    pair = present[:, :, :-1] & present[:, :, 1:]
    scale = (
        ((diff.square() * pair).sum((1, 2)) / (2 * pair.sum((1, 2)).clamp(min=1)))
        .sqrt()
        .clamp(6, 52)
    )
    # Preserve near-field structure and attenuate fine spatial aliasing.
    smooth = F.avg_pool2d(tensor(view).movedim(-1, 1), 3, 1, 1, count_include_pad=False)
    coverage = F.avg_pool2d(present[:, None].float(), 3, 1, 1, count_include_pad=False)
    smooth = torch.where(present[:, None], smooth / coverage.clamp(min=1 / 9), 0.0)
    smooth = smooth.movedim(1, -1).round().numpy().astype("u1")
    pose = observations["paired"][:, :, 4::5]
    projected, valid = projection.forecast(smooth, ground, pose)
    rates = tensor(observations["history"]) * torch.tensor([1.0, 1.0, 2.0] + [0.14] * 6)
    rates = rates.unflatten(1, (4, 5)).mean(2).flatten(1)
    shape = tensor(observations["terrain"])
    depth = F.adaptive_avg_pool2d(shape, (5, 8)).flatten(2).transpose(1, 2)
    tilt = tensor(observations["tilt_prior"]).unflatten(-1, (4, 5)).amax(-1)
    slip = tensor(observations["slip_prior"])[:, :, 4::5]
    actions = torch.cat(
        (
            tensor(observations["plans"]).unflatten(2, (4, 5)).mean(3).flatten(2),
            tensor(pose).flatten(2),
            slip * 10,
            tilt * 8,
        ),
        -1,
    )
    environment = torch.stack(
        (
            scale / 20,
            tensor(ground.height),
            tensor(ground.measured),
            tensor(ground.rotation)[:, 2, 0],
            tensor(ground.rotation)[:, 2, 2],
        ),
        -1,
    )
    d = dict(
        camera=camera,
        rows=rows,
        scale=scale,
        warp=tensor(projected),
        seen=tensor(valid),
        rates=rates,
        depth=depth,
        actions=actions,
        environment=environment,
    )
    if controls:
        other, _ = projection.forecast(
            smooth, ground, observations["rigid"][:, :, 4::5]
        )
        d["rigid"] = tensor(other)
    if any(not torch.isfinite(t).all() for t in d.values()):
        raise ValueError("invalid observed features")
    return d


def baseline(d, name):
    if name == "last":
        return d["camera"][:, None, -1:].expand_as(d["warp"])
    if name == "rows":
        return d["rows"].expand_as(d["warp"])
    if name == "blend":
        return d["rows"] + 0.5 * (d["warp"] - d["rows"])
    if name in ("rigid", "warp"):
        return d[name]
    raise ValueError("unrecognized camera baseline")


def load(root, part, fault="clean", *, controls=True):
    source = root / "source"
    cfg, entries, identity = corpus.catalog(source, part)
    saved, features = cache.read(source, root / "observations", part, fault)
    n = cfg["groups"]
    keys = [k for k in corpus.OBS if k != "encoder" or fault != "no_wheels"]
    observed = {}
    for record in entries:
        i = record["first"]
        s = slice(i, i + record["count"])
        prepared = cache.intervene(corpus.read(source, part, record, keys=keys), fault)
        result = inputs({k: saved[k][s] for k in FIELDS}, prepared, controls=controls)
        for k, v in result.items():
            if k not in observed:
                observed[k] = torch.empty(n, *v.shape[1:], dtype=v.dtype)
            observed[k][s].copy_(v)
    del saved
    y = torch.empty(n, 7, 4, 15, 24, 3, dtype=torch.uint8)
    for record in entries:
        i = record["first"]
        block = corpus.read(source, part, record, keys=["future"])
        y[i : i + record["count"]].copy_(torch.from_numpy(block["future"]))
    return Views(observed, y, dict(source=identity, observations=features), part, fault)
