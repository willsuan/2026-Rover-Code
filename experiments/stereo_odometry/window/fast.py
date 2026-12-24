"""Optional search pruning and a one-frame stereo cache for the RootSIFT observer."""

from __future__ import annotations

import cv2 as cv
import numpy as np
from .. import descriptors, sparse
from . import capture

MARGIN = 0.002


def neighbor_mask(a, b):
    """A loose shortlist. The order and distances still come from BFMatcher.

    For unit vectors the squared distance is 2(1-dot). Allow 5e-5 deviation
    per squared norm plus ample room for rounding of 128 float32 products.
    Use the complete search outside this envelope, including empty gradients.
    """
    if min(len(a), len(b)) < 64 or max(len(a), len(b)) > 3200:
        return None
    for d in (a, b):
        if d.dtype != np.float32 or d.shape != (len(d), 128):
            return None
        norm = np.einsum("ij,ij->i", d, d)
        if not np.all(np.abs(norm - 1.0) <= 5.0e-5):
            return None
    dots = cv.gemm(a, b, 1.0, None, 0.0, flags=cv.GEMM_2_T)
    ids = dots.argmax(axis=1)
    rows = np.arange(len(a))
    best = dots[rows, ids]
    dots[rows, ids] = -np.inf
    second = dots.max(axis=1)
    if not np.isfinite(best).all() or not np.isfinite(second).all():
        return None
    dots[rows, ids] = best
    return (dots >= second[:, None] - MARGIN).view(np.uint8)


def neighbors(a, b, prune=True):
    mask = neighbor_mask(a, b) if prune else None
    return cv.BFMatcher(cv.NORM_L2).knnMatch(a, b, k=2, mask=mask)


def indices(p, q, pairs):
    """Keep the reference ratio, stable order and exact nearest-pixel tie rule."""
    good = sorted(
        (m for m, n in pairs if m.distance < 0.78 * n.distance),
        key=lambda m: m.distance,
    )
    un, vn = np.rint(p).astype(int), np.rint(q).astype(int)
    first, second = set(), set()
    rows, cols = [], []
    for m in good:
        i, j = m.queryIdx, m.trainIdx
        u, v = tuple(un[i]), tuple(vn[j])
        if u not in first and v not in second:
            first.add(u)
            second.add(v)
            rows.append(i)
            cols.append(j)
    return np.array(rows, dtype=int), np.array(cols, dtype=int)


class Frame:
    """Input stays immutable during matching. Disparities belong to this extraction."""

    def __init__(self, view, extractor, budget):
        self.view = view
        self.budget = budget
        self.p, self.d = extractor.extract(view, budget)
        self.ready = np.zeros(len(self.p), bool)
        self.values = np.full(len(self.p), np.nan)
        self.hits = 0
        self.queries = 0

    def disparity(self, index, cache=True):
        if not cache:
            return sparse.disparities(self.view, self.p[index])
        self.queries += len(index)
        needed = index[~self.ready[index]]
        self.hits += len(index) - len(needed)
        if len(needed):
            self.values[needed] = sparse.disparities(self.view, self.p[needed])
            self.ready[needed] = True
        return self.values[index]


def correlate(a, b, ij, *, cache=True):
    i, j = ij
    first = a.disparity(i, cache)
    ok = np.isfinite(first)
    right = j[ok]
    return sparse.Tracks(
        a.p[i[ok]].astype(float),
        b.p[right].astype(float),
        first[ok],
        b.disparity(right, cache),
        np.zeros(len(right)),
    )


def join(a, b, *, prune=True, cache=True):
    if a.view.camera != b.view.camera or a.budget != b.budget:
        raise ValueError("different stereo search settings")
    if min(len(a.p), len(b.p)) < 2:
        return capture.unpack(np.empty((0, 7)))
    pairs = neighbors(a.d, b.d, prune)
    return correlate(a, b, indices(a.p, b.p, pairs), cache=cache)


class Recovery:
    """Same call contract as descriptors.Recovery for immutable views."""

    def __init__(self):
        self.extractor = descriptors.Recovery()
        self.previous = None

    def __call__(self, a, b, *, budget=capture.BUDGET):
        if a.camera != b.camera or type(budget) is not int or not 100 <= budget <= 3000:
            raise ValueError("descriptor_input")
        current = self.previous
        if current is None or current.view is not a or current.budget != budget:
            current = Frame(a, self.extractor, budget)
        following = Frame(b, self.extractor, budget)
        matching = join(current, following)
        self.previous = following
        return matching
