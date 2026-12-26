"""Independent angular matching with signed stereo and exposure-invariant flow."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..distant import angles, support


def contiguous(a):
    return np.require(a, dtype=np.float64, requirements=["C", "A"])


def stereo(pair, xy, reverse=False):
    import _stereo_bearing as native

    first, second = (pair.right, pair.left) if reverse else (pair.left, pair.right)
    return native.stereo(first, second, contiguous(xy), reverse)


def reverse_ok(pair, xy, d):
    right = xy.copy()
    right[:, 0] -= d
    reverse = stereo(pair, right, True)
    return np.abs(reverse - d) <= 0.4


@dataclass(frozen=True)
class Prediction:
    anchor: np.ndarray
    disparity: np.ndarray
    target: np.ndarray
    next_disparity: np.ndarray
    warp: np.ndarray
    counts: dict


def forecast(pair, pose):
    """Use the same independent eligibility budgets as the previous angle tracker."""
    r, t = pose[:3, :3], pose[:3, 3]
    original = support.corners(pair.left)
    raw = stereo(pair, original)
    match = np.isfinite(raw)
    anchor = original[match]
    d = raw[match]
    distance = np.linalg.norm(t)
    rotated = support.bearings(anchor) @ r
    ray = rotated - (t @ r) * d[:, None] / support.FB
    with np.errstate(divide="ignore", invalid="ignore"):
        target = support.pixel(ray)
        parallax = np.linalg.norm(target - support.pixel(rotated), axis=1)
        sigma = (
            np.abs(d)
            * (0.012 + 0.003 * distance)
            / support.C.baseline_m
            * np.linalg.norm(ray, axis=1)
            / ray[:, 2] ** 2
        )
    ids = np.flatnonzero(
        (ray[:, 2] > 0.5) & (sigma <= 0.45) & (parallax <= 8.0) & (d >= -0.75)
    )
    ok = reverse_ok(pair, anchor[ids], d[ids])
    use = ids[ok]
    warp = angles.project_jac(ray[use]) @ r.T[:, :2] / support.FOCAL
    return Prediction(
        anchor[use],
        d[use],
        target[use],
        d[use] / ray[use, 2],
        warp,
        dict(
            corners=len(original), signed=len(anchor), eligible=len(ids), seeds=len(use)
        ),
    )


def track(a, b, cue, mode):
    if mode not in ("native", "gain", "warp", "plane"):
        raise ValueError("unknown flow")
    p = cue.anchor
    q = cue.target
    if not len(p):
        return np.empty((0, 2), float), np.zeros(0, bool)
    if mode == "native":
        current, valid = support.flow(a, b, p, q)
        for i in np.flatnonzero(valid):
            valid[i] = support.consistency(a, b, p[i], current[i]) >= 0.7
        return current, valid

    import _stereo_bearing as native

    warp = np.broadcast_to(np.eye(2), cue.warp.shape) if mode == "gain" else cue.warp
    result = native.track(
        a, b, contiguous(p), contiguous(q), contiguous(warp), mode == "plane"
    )
    current = result[:, :2]
    c = support.C
    border = support.BORDER
    keep = (
        np.isfinite(result).all(axis=1)
        & (current[:, 0] >= border)
        & (current[:, 0] < c.width - border)
        & (current[:, 1] >= border)
        & (current[:, 1] < c.height - border)
    )
    return current, keep


def measure(a, b, cue, mode):
    current, valid = track(a.left, b.left, cue, mode)
    ids = np.flatnonzero(valid)
    value = stereo(b, current[ids])
    okay = np.flatnonzero(np.abs(value - cue.next_disparity[ids]) <= 0.65)
    good = reverse_ok(b, current[ids[okay]], value[okay])
    selected = ids[okay[good]]
    seen = support.Tracks(
        cue.anchor[selected],
        cue.disparity[selected],
        current[selected],
        value[okay[good]],
    )
    return seen, dict(
        **cue.counts, temporal=len(ids), consistent=len(okay), retained=len(selected)
    )
