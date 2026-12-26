"""Evaluate all supported angular interpretations, without selecting an offset."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from edge_witness import reader as Y, support as P

OFFSETS = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))
PAIRS = tuple(product(OFFSETS, repeat=2))
VETOES = ("grouped", "strict", "bounded", "strict_bounded")


def address(pixels, width, pair):
    """Return the valid subset and reinterpreted outer coordinates."""
    delta = np.asarray(pair, dtype=np.int32)[P.eye(pixels)]
    u, v = P.uv(pixels)
    x, y = u + delta[:, 0], v + delta[:, 1]
    ids = pixels + delta[:, 0] + P.WIDE * delta[:, 1]
    valid = (
        (x >= 0)
        & (x < P.WIDE)
        & (y >= 0)
        & (y < P.WIDE)
        & P.inside(ids, width)
        & ~P.inside(ids, P.NATIVE)
    )
    P.validate(ids[valid], width)
    return np.flatnonzero(valid), ids[valid]


@dataclass(frozen=True)
class View:
    columns: np.ndarray
    eyes: np.ndarray
    xy: np.ndarray
    plane: np.ndarray
    side: np.ndarray
    limit: np.ndarray

    @classmethod
    def precompute(cls, cameras, plan, offset):
        use, ids = address(plan.pixels, plan.width, (offset, offset))
        xy, plane = P.project(cameras, ids)
        return cls(use, P.eye(ids), xy, plane, plan.side[use], plan.limit[use])


@dataclass(frozen=True)
class Bank:
    plan: P.Strip
    views: tuple[View, ...]

    @classmethod
    def build(cls, cameras, plan):
        if plan.width != P.PRIMARY:
            raise ValueError("the uncertainty set is registered for 224-pixel fields")
        return cls(plan, tuple(View.precompute(cameras, plan, d) for d in OFFSETS))


def support(xy, sides, limit, eyes):
    excess = np.einsum("ij,ij->i", xy, P.NORMALS[sides]) - limit
    tangent = xy[np.arange(len(xy)), 1 - sides // 2]
    indices = P.groups(sides, tangent)
    outside = excess > P.TOL_MM
    near = (excess <= 0.0) & (excess >= -P.REF_BAND_MM)

    def select(mask):
        return tuple(frozenset(np.unique(indices[mask & (eyes == i)])) for i in (0, 1))

    return select(outside), select(near)


def joint(values):
    """Each eye chooses one offset across all exposures and locations."""
    return [len(a[0] | b[1]) for a, b in product(values, repeat=2)]


def diagnostic(bank, depth, candidate):
    if depth.shape != (P.BURST, len(bank.plan.pixels)):
        raise ValueError("unexpected depth shape")
    identity, shifted, close, positive = [], [], [], []
    for view in bank.views:
        mask = P.positive(depth[:, view.columns], view.plane)
        xy = view.xy[mask]
        sides, bound, eyes = view.side[mask], view.limit[mask], view.eyes[mask]
        positive.append(tuple(int((eyes == i).sum()) for i in (0, 1)))
        raw, _ = support(xy, sides, bound, eyes)
        proposed, inside = support(candidate.apply(xy), sides, bound, eyes)
        identity.append(raw)
        shifted.append(proposed)
        close.append(inside)
    return dict(
        positive=[a[0] + b[1] for a, b in product(positive, repeat=2)],
        outside_identity=joint(identity),
        outside_candidate=joint(shifted),
        near_candidate=joint(close),
    )


def decision(data):
    if data is None:
        return dict.fromkeys(VETOES, False)
    origin = data["outside_identity"]
    proposal = data["outside_candidate"]
    near = data["near_candidate"]
    possible = [
        n < P.GROUPS and s >= P.GROUPS for n, s in zip(proposal, near, strict=True)
    ]
    return dict(
        grouped=proposal[0] >= P.GROUPS,
        strict=not (possible[0] and origin[0] >= P.GROUPS),
        bounded=min(proposal) >= P.GROUPS,
        strict_bounded=not (any(possible) and min(origin) >= P.GROUPS),
    )


def verify(data, expected, limit):
    if (data is None) != (expected["evidence"] is None):
        raise ValueError("different activation")
    if data is not None:
        if any(len(seq) != len(PAIRS) for seq in data.values()):
            raise ValueError("incomplete assignment table")
        for n, i, c, k in zip(
            data["positive"],
            data["outside_identity"],
            data["outside_candidate"],
            data["near_candidate"],
            strict=True,
        ):
            if (
                not all(type(v) is int for v in (n, i, c, k))
                or not 0 <= i <= n <= limit
                or min(c, k) < 0
                or c + k > n
            ):
                raise ValueError("invalid assignment counts")
        evidence = expected["evidence"]
        first = dict(
            positive=evidence["positive"],
            outside_identity=evidence["identity"]["outside"],
            outside_candidate=evidence["candidate"]["outside"],
            near_candidate=evidence["candidate"]["near"],
        )
        if first != {k: v[0] for k, v in data.items()}:
            raise ValueError("changed measured support under the original indexing")
    selected = decision(data)
    if (
        selected["grouped"] != expected["withdraw"]["grouped"]
        or selected["strict"] != expected["withdraw"]["strict"]
        or selected["bounded"]
        and not selected["grouped"]
    ):
        raise ValueError("different measured control")
    return selected


def assess(bank, depth, candidate, prior):
    evidence = (
        diagnostic(bank, depth, candidate) if Y.active(candidate, prior) else None
    )
    return dict(evidence=evidence, withdraw=decision(evidence))
