"""Numerical evidence for independent, bounded corrections to a blind displacement."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from . import metric, spectrum, alignment

METHODS = (
    "prior",
    "left",
    "ordinary",
    "checked",
    "spectral",
    "guarded",
    "constant",
    "appearance",
    "context",
    "projected",
    "limited",
    "projected_constant",
    "projected_appearance",
    "projected_context",
)
FITTED = ("constant", "appearance", "context")
COUNTS = {"appearance": 23, "context": 32}
PROJECTIONS = ("close", "offset", "discordant", "unknown")


def vector(e, r):
    a, b, p = r.left, r.right, r.both
    u = e.rotations[1]
    theta = math.atan2(u[1, 0], u[0, 0])
    features = [
        *p.shift,
        np.linalg.norm(p.shift),
        p.best,
        p.margin,
        p.side,
        p.center,
        p.best - p.center,
        float(p.edge),
        p.support / 10000.0,
        p.contrast,
        r.difference,
        np.linalg.norm(a.shift - p.shift),
        np.linalg.norm(b.shift - p.shift),
        min(a.best, b.best),
        min(a.margin, b.margin),
        min(a.side, b.side),
        abs(a.best - b.best),
        abs(a.margin - b.margin),
        abs(a.side - b.side),
        abs(a.contrast - b.contrast),
        abs(a.center - b.center),
        float(a.edge or b.edge),
        *e.prior,
        np.linalg.norm(e.prior),
        theta,
        *e.rotations[0, 2, :2],
        *u[2, :2],
        e.blocks * 0.1,
    ]
    out = np.array(features, dtype=float)
    if out.shape != (COUNTS["context"],) or not np.isfinite(out).all():
        raise ValueError("invalid match features")
    return out


def present(r):
    return bool(r.left.valid and r.right.valid and r.both.valid)


def accepted(r):
    p = r.both
    return (
        present(r)
        and p.best >= 0.045
        and p.margin >= 0.020
        and r.difference <= 0.035
        and not p.edge
    )


@dataclass(frozen=True)
class Evidence:
    early: np.ndarray  # Single eye and conventional variants, displacements from prior
    spectral: np.ndarray  # two projections including shift in the first two channels
    supported: np.ndarray
    accepted: np.ndarray
    status: str
    changes: np.ndarray

    def arrays(self):
        return dict(
            early=self.early,
            spectral=self.spectral,
            supported=self.supported,
            accepted=self.accepted,
            changes=self.changes,
        )


def measure(e):
    grids = metric.grids(e)
    raw = metric.conventional(grids)
    base = spectrum.match(grids)
    secondary = alignment.hypothesis(e)
    projections = (base, secondary.match or base)
    return Evidence(
        np.stack([raw.left.shift, raw.both.shift, raw.both.shift * raw.guarded]),
        np.stack([vector(e, x) for x in projections]),
        np.array([present(x) for x in projections]),
        np.array([accepted(x) for x in projections]),
        secondary.status,
        np.stack([secondary.delta, secondary.spread]),
    )


def variants(x, model):
    """Return offsets. Inputs and output are batched with the same leading axis."""
    v = x["spectral"]
    n = len(v)
    zero = np.zeros((n, 2))
    out = dict(
        prior=zero,
        left=x["early"][:, 0],
        ordinary=x["early"][:, 1],
        checked=x["early"][:, 2],
    )
    for j, prefix in enumerate(("", "projected_")):
        delta = v[:, j, :2] * x["supported"][:, j, None]
        out["projected" if j else "spectral"] = delta
        out["limited" if j else "guarded"] = delta * x["accepted"][:, j, None]
        for name in FITTED:
            alpha = model.fraction(name, v[:, j])
            out[prefix + name] = delta * alpha[:, None]
    if tuple(out) != METHODS or any(
        y.shape != (n, 2) or not np.isfinite(y).all() for y in out.values()
    ):
        raise ValueError("inconsistent corrections")
    return out
