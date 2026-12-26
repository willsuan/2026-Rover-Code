"""Generate two mark layouts on a single physical release without changing depth."""

from __future__ import annotations
from math import cos, sin
import numpy as np
from release_reference import fixture as prior
from table_witness import fixture as base, measure as M

from .placement import NATIVE

LAYOUTS = ("native", "relocated")


def locations(seed, key, centers):
    marks = prior.corners(seed, key)
    if centers == NATIVE:
        return marks
    nominal = prior.corners(seed, "nominal")
    for code, origin, target in zip(M.WITNESS, NATIVE, centers, strict=True):
        if code not in marks:
            continue
        xyz = nominal[code].copy()
        xyz[:, :2] += np.subtract(target, origin)
        if key == "shared":
            xyz[:, :2] = base.change(seed).apply(xyz[:, :2])
        if key == "coupled":
            a = -prior.BIAS_RAD
            r = np.array([[cos(a), -sin(a), 0], [sin(a), cos(a), 0], [0, 0, 1.0]])
            xyz = (xyz + prior.B.ORIGIN_MM) @ r.T - prior.B.ORIGIN_MM
        marks[code] = xyz
    return marks


def render(cameras, layers, seed, centers, key):
    marks = locations(seed, key, centers)
    frames = [
        prior.render(c, seed, marks, i, layer)
        for i, (c, layer) in enumerate(zip(cameras, layers, strict=True))
    ]
    images, hidden = zip(*frames, strict=True)
    return list(images), list(hidden)


def windows(cameras, layers, q, depth, seed, layout, *, keys=prior.CASES):
    memo = {}
    for key in keys:
        eyes = prior.reported(cameras, depth, seed, key)
        changed = q.copy()
        if key in ("encoder", "coupled"):
            changed[0] += prior.BIAS_RAD
        kind = key if key in ("plate", "shared", "missing", "coupled") else "nominal"
        if kind not in memo:
            memo[kind] = {
                name: render(cameras, layers, seed, centers, kind)
                for name, centers in layout.items()
            }
        yield key, eyes, changed.tolist(), memo[kind]
