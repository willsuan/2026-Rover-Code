"""Differentiate a broken camera trajectory and its rotation-invariant leg geometry."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..trails import measure
from . import model


@dataclass(frozen=True)
class Stream:
    delta: np.ndarray
    counts: np.ndarray
    breaks: np.ndarray

    @classmethod
    def camera(cls, rows):
        delta = np.stack([r["transform"] if r["accepted"] else np.eye(4) for r in rows])
        count = np.array(
            [[r["tracks"], r["supported"], r["landmarks"], r["long"]] for r in rows]
        )
        breaks = np.array([not r["accepted"] for r in rows], bool)
        if not breaks[0]:
            raise ValueError("expected an initial camera row")
        return cls(delta, count, breaks)

    def sum_segments(self, terms):
        """The start of each segment has no increment and no inherited derivative."""
        total = np.zeros_like(terms)
        index = np.r_[np.flatnonzero(self.breaks), len(self.delta)]
        for a, b in zip(index, index[1:]):
            np.cumsum(terms[a + 1 : b], axis=0, out=total[a + 1 : b])
        return total

    def integrate(self, design, factor, weights, *, derivatives):
        correction, omega, ds, dw = design.offsets(weights)
        delta, left = model.rotations(omega)
        local = delta @ self.delta[:, :3, :3]
        before = np.empty_like(local)
        orientation = np.eye(3)
        for i, rotation in enumerate(local):
            if self.breaks[i]:
                orientation = np.eye(3)
            before[i] = orientation
            orientation = orientation @ rotation
        raw = np.einsum("nij,nj->ni", before, self.delta[:, :3, 3])
        motion = raw * (factor + correction)[:, None]
        path = self.sum_segments(motion)
        if not derivatives:
            return path, None
        n, k = design.distance.shape
        m = design.rotation.shape[1]
        # Left tangent of the accumulated orientation. A local angular change is
        # rotated into this segment's axes before adding it to the tangent.
        local_jac = np.zeros((n, 3, k + 3 * m))
        for axis in range(3):
            start = k + axis * m
            local_jac[:, axis, start : start + m] = design.rotation * dw[:, axis, None]
        change = before @ left @ local_jac
        previous = self.sum_segments(change) - change
        # Translation uses the *preceding* pose. Current rotation changes only
        # later translations. d(Rv) = -skew(Rv) dtheta for a left perturbation.
        jac = -model.skew(motion) @ previous
        jac[:, :, :k] += raw[:, :, None] * (design.distance * ds[:, None])[:, None, :]
        return path, self.sum_segments(jac)


def normal(vectors):
    length = np.linalg.norm(vectors, axis=1)
    return vectors / np.maximum(1e-12, length[:, None]), length


def angles(a, b):
    sine = np.linalg.norm(np.cross(a, b), axis=1)
    cosine = np.einsum("ni,ni->n", a, b)
    return np.arctan2(sine, cosine), sine, cosine


@dataclass(frozen=True)
class Target:
    length: int
    first: tuple
    second: tuple | None
    truth: np.ndarray
    sigma: float

    def error(self, xyz, jacobian):
        i, j = self.first
        u, d = normal(xyz[j] - xyz[i])
        if self.second is None:
            value = d
            a = u
        else:
            k, end = self.second
            v, e = normal(xyz[end] - xyz[k])
            value, sine, cosine = angles(u, v)
            a = (cosine[:, None] * u - v) / np.maximum(1e-12, d * sine)[:, None]
            b = (cosine[:, None] * v - u) / np.maximum(1e-12, e * sine)[:, None]
        err = (value - self.truth) / self.sigma
        if jacobian is None:
            return err, None
        diff = np.einsum("ni,nij->nj", a, jacobian[j] - jacobian[i])
        if self.second is not None:
            diff += np.einsum("ni,nij->nj", b, jacobian[end] - jacobian[k])
        return err, diff / self.sigma


def targets(gps, raw):
    """Freeze supported windows using only survey clocks and the unmodified camera."""
    distance = np.r_[0.0, np.linalg.norm(np.diff(gps, axis=0), axis=1).cumsum()]
    n = len(distance)
    leg = np.searchsorted(distance, distance + 10)
    lengths, turns = [], []
    for length in (10, 25, 50, 100):
        advance = np.searchsorted(distance, distance + length)
        start = np.flatnonzero(advance < n)
        end = advance[start]
        ok = raw.segments[start] == raw.segments[end]
        i, j = start[ok], end[ok]
        if length <= 25 and len(i):
            scale = np.linalg.norm(gps[j] - gps[i], axis=1)
            lengths.append(Target(length, (i, j), None, scale, 0.02 + 0.001 * length))
        b, d = leg[i], leg[j]
        keep = d < n
        a, b, c, d = i[keep], b[keep], j[keep], d[keep]
        keep = raw.segments[a] == raw.segments[d]
        for pos in (gps, raw.xyz):
            keep &= np.linalg.norm(pos[b] - pos[a], axis=1) > 0.5
            keep &= np.linalg.norm(pos[d] - pos[c], axis=1) > 0.5
        if keep.any():
            a, b, c, d = a[keep], b[keep], c[keep], d[keep]
            target = angles(gps[b] - gps[a], gps[d] - gps[c])[0]
            turns.append(
                Target(
                    length,
                    (a, b),
                    (c, d),
                    target,
                    float(np.deg2rad(0.24 + 0.009 * length)),
                )
            )
    if not lengths or not turns:
        raise ValueError("no measurable leg pair")
    return lengths, turns


@dataclass(frozen=True)
class Route:
    camera: Stream
    ratio: float
    lengths: list
    turns: list

    @classmethod
    def observed(cls, rows, gps):
        if gps.shape != (len(rows), 3) or not np.isfinite(gps).all():
            raise ValueError("unmatched survey")
        raw = measure.Chain.from_rows(rows)
        return cls(Stream.camera(rows), measure.ratio(gps, raw), *targets(gps, raw))

    def describe(self):
        return {
            label: {str(t.length): len(t.truth) for t in group}
            for label, group in (("length", self.lengths), ("angle", self.turns))
        }
