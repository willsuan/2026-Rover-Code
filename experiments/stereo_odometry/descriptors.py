"""Sparse temporal recovery by descriptor matching, with one cached view."""

from __future__ import annotations
import cv2 as cv
import numpy as np

from .sparse import Tracks, disparities, match as flow_match


class Recovery:
    def __init__(self, *, selective=False, root=True):
        self.selective = selective
        self.root = root
        self.previous = None
        self.cached = None
        self.detector = None
        self.budget = None
        self.counts = dict(flow=0, descriptors=0)

    def extract(self, view, budget):
        if self.budget != budget:
            self.detector = cv.SIFT_create(
                nfeatures=budget, contrastThreshold=0.014, edgeThreshold=12
            )
            self.budget = budget
        keys, features = self.detector.detectAndCompute(view.left, None)
        points = np.array([k.pt for k in keys], dtype=np.float32).reshape(-1, 2)
        if len(points) and self.root:
            features = np.sqrt(
                features / np.maximum(1.0, features.sum(axis=1, keepdims=True))
            )
        return points, features

    def __call__(self, a, b, *, budget=1150):
        if a.camera != b.camera or not 100 <= budget <= 3000:
            raise ValueError("descriptor_input")
        if self.selective:
            data = flow_match(a, b, budget=600)
            if (
                len(data) >= 115
                and np.count_nonzero(np.isfinite(data.next_disparity)) >= 55
            ):
                self.counts["flow"] += 1
                self.previous = self.cached = None
                return data
        self.counts["descriptors"] += 1
        p, d = (
            self.cached
            if self.previous is a and self.budget == budget
            else self.extract(a, budget)
        )
        q, e = self.extract(b, budget)
        self.previous = b
        self.cached = q, e
        if len(p) < 2 or len(q) < 2:
            empty = np.empty(0)
            return Tracks(np.empty((0, 2)), np.empty((0, 2)), empty, empty, empty)
        pairs = cv.BFMatcher(cv.NORM_L2).knnMatch(d, e, k=2)
        good = sorted(
            (m for m, n in pairs if m.distance < 0.78 * n.distance),
            key=lambda m: m.distance,
        )
        # Each measured location contributes at most once. A feature with two
        # gradient orientations does not provide two independent constraints.
        used_a = set()
        used_b = set()
        left, right = [], []
        for candidate in good:
            i, j = candidate.queryIdx, candidate.trainIdx
            u = tuple(np.rint(p[i]).astype(int))
            v = tuple(np.rint(q[j]).astype(int))
            if u not in used_a and v not in used_b:
                used_a.add(u)
                used_b.add(v)
                left.append(i)
                right.append(j)
        x, y = p[left], q[right]
        first = disparities(a, x)
        ok = np.isfinite(first)
        return Tracks(
            x[ok].astype(float),
            y[ok].astype(float),
            first[ok],
            disparities(b, y[ok]),
            np.zeros(int(ok.sum())),
        )
