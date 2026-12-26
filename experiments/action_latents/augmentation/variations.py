"""Paired fit-only transforms. Future observations never become model inputs."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import torch

from .. import cache, corpus, table
from ..imagine import distances, field, joint, sample, views

METHODS = ("mirror", "noise", "mean", "flow", "shifted", "joint")
SIZES = {"noise": 2, "mean": 1, "flow": 2, "joint": 2}
CLIP = (7, 4, 15, 24, 3)


def mirror_x(x):
    """Reflect body-left, keeping a proposal in its original array position."""
    if set(x) != {
        "history",
        "past",
        "sampled",
        "prior",
        "plans",
        "camera",
        "terrain",
        "logit",
    }:
        raise ValueError("unexpected input field")
    # The last eight stencil features use side-relative axes already.
    z = dict(
        x,
        sampled=x["sampled"].flip(3),
        plans=x["plans"].flip(-1),
        terrain=x["terrain"].flip(-2),
        camera=x["camera"].flip(-2),
    )
    for key in ("history", "past"):
        z[key] = x[key][..., [1, 0, 2, 6, 7, 8, 3, 4, 5]]
        z[key][..., 2].neg_()
    z["prior"] = x["prior"] * x["prior"].new_tensor([1, -1, -1, 1, 1])
    return z


def mirror_y(y):
    if set(y) != {"physical", "readings", "views", "contact", "stamp"}:
        raise ValueError("unexpected target field")
    rates = y["readings"][..., [3, 4, 5, 0, 1, 2, 6]]
    rates[..., 6].neg_()
    return dict(
        y,
        physical=y["physical"] * y["physical"].new_tensor([1, -1, -1, 1, 1]),
        readings=rates,
        views=y["views"].flip(-2),
    )


def augment(x, y, reflected, use, replacement):
    """Table.batch with an integer index makes independent writable arrays."""
    if replacement is not None:
        if (
            replacement.shape != y["views"][use].shape
            or replacement.dtype != torch.uint8
        ):
            raise ValueError("camera variants")
        y["views"][use] = replacement
    for data, transform in ((x, mirror_x), (y, mirror_y)):
        for k, v in transform({k: v[reflected] for k, v in data.items()}).items():
            data[k][reflected] = v
    return x, y


def bytes_hash(tensor):
    if tensor.dtype != torch.uint8 or not tensor.is_contiguous():
        raise ValueError("RGB bytes")
    return sha256(memoryview(tensor.numpy()).cast("B")).hexdigest()


@torch.no_grad()
def render(inputs, base, scales, noise):
    """Generate all four instants from causal camera fields, with shared draws."""
    z, mu = joint.evidence(base, inputs)
    composed = scales.draw(base, z, noise)["combined"][:2]
    result = {
        "mean": field.add(inputs, mu)[None],
        "joint": field.add(inputs, mu + composed),
        "flow": sample.generator(base, inputs, noise[:2], 8),
    }
    if any(not t.isfinite().all() for t in result.values()):
        raise ValueError("non-finite generated view")
    return result


@torch.no_grad()
def prepare(root, train, base, scales):
    """All synthetic frames come from the same start and training shard."""
    if train.part != "fit" or train.fault != "clean":
        raise ValueError("fit starts only")
    source = root / "source"
    _, blocks, code = corpus.catalog(source, "fit")
    observed, key = cache.read(source, root / "observations", "fit", "clean")
    if train.hashes != dict(source=code, observations=key) or len(train) != len(
        observed["camera"]
    ):
        raise ValueError("fit data identity")
    banks = {
        name: torch.empty(len(train), count, *CLIP, dtype=torch.uint8)
        for name, count in SIZES.items()
    }
    for block in blocks:
        idx = slice(block["first"], block["first"] + block["count"])
        obs = {key: observed[key][idx] for key in views.FIELDS}
        raw = corpus.read(source, "fit", block, keys=corpus.OBS)
        causal = views.inputs(obs, raw, controls=False)
        rng = torch.Generator().manual_seed(900701 + block["first"])
        n = block["count"]
        noise = torch.randn(distances.DRAWS, n, 1, 40, 108, generator=rng)
        result = render(causal, base, scales, noise)
        # The deliberately simple noise control perturbs the observed label.
        eps = torch.randn(2, n, 1, *CLIP[1:], generator=rng)
        result["noise"] = train.targets["views"][idx].float()[None] + 15 * eps
        for key, sample_set in result.items():
            banks[key][idx].copy_(sample_set.transpose(0, 1).round().clamp(0, 255))
    return banks


@dataclass(frozen=True)
class FitTable:
    """The draws are indexed by epoch and start, independent of batch order."""

    source: table.Table
    method: str
    bank: torch.Tensor | None
    schedule: torch.Tensor
    visits: torch.Tensor

    @classmethod
    def create(cls, train, banks, method, epochs, seed):
        if (
            method not in METHODS
            or train.part != "fit"
            or train.fault != "clean"
            or len(train) < 2
        ):
            raise ValueError("fit starts only")
        key = "flow" if method == "shifted" else method
        rgb = None
        if key != "mirror":
            rgb = banks[key]
            if rgb.shape != (len(train), SIZES[key], *CLIP) or rgb.dtype != torch.uint8:
                raise ValueError("draw layout")
        rng = torch.Generator().manual_seed(seed + 431003)
        schedule = torch.randint(
            2, (epochs, len(train), 3), generator=rng, dtype=torch.uint8
        )
        return cls(
            train, method, rgb, schedule, torch.zeros(len(train), dtype=torch.long)
        )

    @property
    def part(self):
        return self.source.part

    @property
    def fault(self):
        return self.source.fault

    @property
    def hashes(self):
        return self.source.hashes

    def __len__(self):
        return len(self.source)

    def batch(self, idx):
        if (
            not isinstance(idx, torch.Tensor)
            or idx.dtype != torch.long
            or idx.ndim != 1
            or not len(idx)
            or len(idx.unique()) != len(idx)
            or idx.min() < 0
            or idx.max() >= len(self)
        ):
            raise ValueError("independent training indices required")
        epoch = self.visits[idx]
        if epoch.max() >= len(self.schedule):
            raise ValueError("too many updates")
        self.visits[idx] += 1
        flipped, use, draw = self.schedule[epoch, idx].T.bool()
        replacement = None
        if self.bank is not None:
            sample_index = draw[use].long() % self.bank.shape[1]
            replacement = self.bank[idx[use], sample_index]
            if self.method == "shifted":
                replacement = replacement.roll(3, dims=1)
        return augment(*self.source.batch(idx), flipped, use, replacement)

    def finish(self):
        if not torch.all(self.visits == len(self.schedule)):
            raise ValueError("incomplete matched fit")
        return bytes_hash(self.schedule)
