"""Separate pre-decision tensors from supervision and optional target views."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch

from . import corpus, cache, frozen

SUBSTEPS = (4, 9, 14, 19)


@dataclass(frozen=True)
class Table:
    inputs: dict[str, torch.Tensor]
    targets: dict[str, torch.Tensor]
    hashes: dict[str, str]
    part: str
    fault: str

    def __len__(self):
        return len(self.inputs["history"])

    def batch(self, idx):
        return tuple(
            {k: v[idx] for k, v in d.items()} for d in (self.inputs, self.targets)
        )

    def to(self, device):
        def convert(data):
            return {k: v.to(device) for k, v in data.items()}

        return Table(
            convert(self.inputs),
            convert(self.targets),
            self.hashes,
            self.part,
            self.fault,
        )


def control(rows, *, blind=False):
    """Maps the same causal fields for a batch or a single stacked start."""

    def floats(name):
        return torch.from_numpy(np.ascontiguousarray(rows[name], dtype=np.float32))

    history = floats("history")
    past = history * history.new_tensor([3, 3, 4] + [0.42] * 6)
    phase = floats("paired")[:, :, 4::5]
    slip = floats("slip_prior")[:, :, 4::5]
    tilt = floats("tilt_prior").unflatten(2, (4, 5)).amax(3)
    prior = torch.cat((phase, slip[..., None], tilt[..., None]), dim=-1)
    risk = floats("risk")
    if blind:
        # Remove even the transfer risk prior from the no-encoder model.
        risk = torch.full_like(risk, 0.05)
    return dict(
        past=past,
        history=history,
        camera=(floats("camera") - 128.0) / 64.0,
        terrain=floats("terrain"),
        plans=floats("plans"),
        sampled=floats("timeline"),
        prior=prior,
        logit=torch.logit(risk.clamp(1e-5, 1 - 1e-5)),
    )


def supervision(batch, *, blind=False):
    path = batch["path"][:, :, 4::5]
    slip = batch["slip"][:, :, 4::5]
    tilt = batch["tilt"].reshape(len(path), 7, 4, 5).max(-1)
    y = np.concatenate([path, slip[..., None], tilt[..., None]], axis=-1)
    future_rates = batch["future_rates"].copy()
    if blind:
        future_rates[..., :6] = 0
    return dict(
        physical=torch.from_numpy(y),
        contact=torch.from_numpy(batch["first_ms"] < 65535),
        stamp=torch.from_numpy(batch["first_ms"].astype(np.int32)),
        views=torch.from_numpy(batch["future"]),
        readings=torch.from_numpy(future_rates),
    )


def load(root, part, *, fault="clean", video=None, device="cpu"):
    root = Path(root)
    source = root / "source"
    _, entries, h = corpus.catalog(source, part)
    data, cache_hash = cache.read(source, root / "observations", part, fault)
    blind = fault == "no_wheels"
    x = control(data, blind=blind)
    hashes = dict(source=h, observations=cache_hash)
    if video is not None:
        if video not in ("fp32", "bf16", "fp16"):
            raise ValueError("video encoding")
        if fault in ("masked", "blank"):
            raise ValueError("recompute disturbed video features or abstain")
        features, v_hash = frozen.read(source, root / ("video-" + video), part)
        if fault == "wrong_view":
            features = np.concatenate(
                [
                    np.roll(features[e["first"] : e["first"] + e["count"]], 1, axis=0)
                    for e in entries
                ]
            )
        x["frozen"] = torch.from_numpy(features.astype(np.float32))
        hashes["frozen"] = v_hash
    # Join training-only labels after all transformations that can affect inputs.
    labels = []
    for e in entries:
        fields = corpus.read(
            source,
            part,
            e,
            keys=("path", "tilt", "slip", "first_ms", "future", "future_rates"),
        )
        labels.append(supervision(fields, blind=blind))
    y = {k: torch.cat([d[k] for d in labels], 0) for k in labels[0]}
    return Table(x, y, hashes, part, fault).to(device)
