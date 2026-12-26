"""Bind independent causal and outcome blocks to one immutable set of starts."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
from .. import forecast, corpus, evaluation
from . import surface, predictor


@dataclass(frozen=True)
class Dataset:
    features: dict
    results: dict
    hashes: dict
    part: str
    fault: str

    def __len__(self):
        return len(self.features["past"])

    def batch(self, key):
        return {k: v[key] for k, v in self.features.items()}

    def labels(self, key):
        return {k: v[key] for k, v in self.results.items()}


def join(group, channels, ids):
    q = group.data
    if (
        ids != q.hashes
        or q.fault == "no_wheels"
        or channels.shape != (len(q), *surface.DIM)
        or channels.dtype != np.float16
        or not np.isfinite(channels).all()
    ):
        raise ValueError("registered sensor data required")
    values = {k: q.inputs[k] for k in predictor.XKEYS if k != "surface"}
    values["surface"] = torch.from_numpy(channels).float()
    stamp = predictor.bins(q.targets["stamp"])
    if not torch.equal(stamp < 4, q.targets["contact"]):
        raise ValueError("inconsistent contact targets")
    targets = dict(first=stamp, physical=q.targets["physical"])
    return Dataset(values, targets, ids, q.part, q.fault)


def load(root, part, fault="clean", *, pilot=False, keep=False):
    if pilot and part not in ("fit", "dev"):
        raise ValueError("only development available to pilot")
    src = evaluation.source_identity(root, part) if not pilot else None
    fields, ids = surface.collect(root, part, fault)
    # Outcome labels are read only after all image preparation completes.
    group = forecast.panel(root, part, fault)
    training = join(group, fields, ids)
    if not pilot and (len(training) != corpus.COUNTS[part] or ids["source"] != src):
        raise ValueError("wrong source population")
    return (training, group) if keep else training
