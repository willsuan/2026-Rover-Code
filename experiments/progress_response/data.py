"""Maintain physical-drive grouping when constructing or evaluating queries."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from . import capture as A, features as F


def grouped(panel):
    x = panel.arrays
    return Rows(
        A.windows(x["evidence"]),
        A.windows(x["requests"], future=True),
        *(x[k].reshape(-1, F.FUTURE, 3) for k in ("recurrent", "identified", "target")),
    )


@dataclass(frozen=True)
class Rows:
    past: np.ndarray
    proposal: np.ndarray
    baseline: np.ndarray
    identified: np.ndarray
    target: np.ndarray

    def __len__(self):
        return len(self.past)

    def take(self, index):
        return Rows(*(v[index] for v in vars(self).values()))

    def windows(self, limit=256):
        for i in range(0, len(self), limit):
            yield self.take(slice(i, i + limit))

    @classmethod
    def merge(cls, panels):
        parts = [grouped(g) for g in panels]
        return cls(
            *(np.concatenate([getattr(d, k) for d in parts], 0) for k in vars(parts[0]))
        )


@dataclass(frozen=True)
class Training:
    train: Rows
    dev: Rows
    keys: dict
    earlier: int
    each: int
    drives: tuple

    def metric(self, errors):
        if errors.shape != (len(self.dev), 20) or not np.isfinite(errors).all():
            raise ValueError("development score shape")
        e = errors[:, -1].reshape(-1, A.N).mean(1)
        panels = e[self.earlier :].reshape(len(A.R.VIEWS), 2, self.each).mean(0)
        groups = (e[: self.earlier], *panels)
        summary = {
            k: dict(mean=float(v.mean()), p95=float(np.quantile(v, 0.95)))
            for k, v in zip(("earlier", "random", "selected"), groups, strict=True)
        }
        return dict(
            metric=float(
                np.mean([r["mean"] + 0.25 * r["p95"] for r in summary.values()])
            ),
            development=summary,
        )


def keys(groups):
    result = {}
    for d in groups:
        if set(result) & set(d.keys):
            raise ValueError("repeated forecast group")
        result.update(d.keys)
    return result


def training(folder, *, pilot=False):
    fit = [A.read(folder, k, pilot=pilot) for k in A.FIT]
    earlier, *variants = [A.read(folder, k, pilot=pilot) for k in A.DEV]
    A.separate(*fit, earlier, variants[0])
    A.match(variants)
    if len(variants[0]) % 2:
        raise ValueError("incomplete challenge pairs")
    return Training(
        Rows.merge(fit),
        Rows.merge([earlier, *variants]),
        keys([*fit, earlier, *variants]),
        len(earlier),
        len(variants[0]) // 2,
        tuple(k for p in (*fit, earlier, variants[0]) for k in p.drives),
    )
