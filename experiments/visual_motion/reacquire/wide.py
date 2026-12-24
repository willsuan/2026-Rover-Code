"""Independent validation of large visual corrections after an outage."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import numpy as np
import cv2

from . import metric as M, spectrum as S, observer, features

HALF = 60


def volume(earlier, later):
    """Use the same window as the local spectrum, retaining distant peaks."""
    r = M.RADIUS
    inner = M.Raster(earlier.detail[r:-r, r:-r], earlier.valid[r:-r, r:-r])
    size = 2 * HALF + 1
    if int((inner.valid * later.valid).sum()) < M.MIN_POINTS:
        return np.zeros((size, size))
    a, b = S.masked(inner), S.masked(later)
    for values, grid in ((a, inner), (b, later)):
        contrast = np.sqrt(
            np.sum(values**2) / max(1, np.sum(grid.valid * S.window() ** 2))
        )
        if contrast < M.MIN_CONTRAST:
            return np.zeros((size, size))
    a, b = S.fourier(a), S.fourier(b)
    cross = cv2.mulSpectrums(a, b, 0, conjB=True)
    energy = (
        a[:, :, 0] ** 2 + a[:, :, 1] ** 2 + b[:, :, 0] ** 2 + b[:, :, 1] ** 2
    ) * 0.5
    power = energy + 0.025 * energy.mean()
    norm = float((energy / power).mean())
    scores = (
        cv2.idft(cross / power[:, :, None], flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)
        / norm
    )
    k = np.arange(-HALF, HALF + 1)
    return scores[np.ix_(k, k)].astype(float)


@dataclass(frozen=True)
class Proposal:
    delta: np.ndarray
    score: float
    margin: float
    disagreement: float
    edge: bool


def peak(score):
    i, j = np.unravel_index(score.argmax(), score.shape)
    delta = M.refine(score, i, j) + M.RES * (M.RADIUS - HALF)
    return i, j, delta


def proposal(e):
    e.check()
    left, right = (volume(*g) for g in M.grids(e))
    if min(left.max(), right.max()) <= 0.0:
        return Proposal(np.zeros(2), 0.0, 0.0, 0.0, False)
    score = 0.5 * (left + right)
    i, j, delta = peak(score)
    best = float(score[i, j])
    if best <= 0.0:
        return Proposal(np.zeros(2), 0.0, 0.0, 0.0, False)
    y, x = np.ogrid[: score.shape[0], : score.shape[1]]
    margin = best - max(0.0, float(score[(x - j) ** 2 + (y - i) ** 2 >= 25].max()))
    diff = float(np.linalg.norm(peak(left)[2] - peak(right)[2]))
    edge = bool(min(i, j, 2 * HALF - i, 2 * HALF - j) == 0)
    return Proposal(delta, best, margin, diff, edge)


def reverse(e):
    """Last horizontal frame from first. Rotate the displacement as well as negating it."""
    a = e.rotations[1]
    yaw = math.atan2(a[1, 0], a[0, 0])
    c, s = math.cos(yaw), math.sin(yaw)
    q = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    result = M.Exposure(
        e.pixels[::-1], q @ e.rotations[::-1], -(q[:2, :2] @ e.prior), e.blocks
    )
    return result, q[:2, :2]


def credible(match):
    return (
        features.present(match)
        and match.both.best >= 0.040
        and match.both.margin >= 0.016
        and match.difference <= 0.040
        and np.linalg.norm(match.both.shift) <= 0.05
    )


@dataclass(frozen=True)
class Check:
    delta: np.ndarray | None
    reason: str


def confirm(e, p):
    if np.max(abs(p.delta)) <= M.RADIUS * M.RES:
        return Check(None, "inside")
    if p.edge or p.score < 0.032 or p.margin < 0.012 or p.disagreement > 0.045:
        return Check(None, "uncertain")
    centered = replace(e, prior=e.prior + p.delta)
    if np.linalg.norm(centered.prior) > min(2.6, 0.145 * e.blocks + 0.08):
        return Check(None, "range")
    f = S.match(M.grids(centered))
    if not credible(f):
        return Check(None, "forward")
    inverse, q = reverse(centered)
    b = S.match(M.grids(inverse))
    back = -(q.T @ b.both.shift)
    if not credible(b) or np.linalg.norm(back - f.both.shift) > 0.025:
        return Check(None, "reverse")
    return Check(p.delta + 0.5 * (f.both.shift + back), "")


def compare(e, reader):
    selected = observer.estimate(e, reader.method, reader)
    local = observer.estimate(e, "spectral")
    p = proposal(e)
    check = confirm(e, p)
    prior = e.prior
    reference = prior + selected.correction
    estimates = dict(
        prior=prior,
        local=prior + local.correction,
        selected=reference,
        wide=prior + p.delta,
        checked=prior + check.delta if check.delta is not None else reference,
    )
    return estimates, p, check
