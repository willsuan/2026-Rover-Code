"""One pair of nominal spectra for the local and extended checks.

Only the optional first plane can be prepared before the camera returns. This
module compares the frozen learned and geometric paths, with no steering API.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import cv2

from .. import profile
from . import (
    alignment as A,
    metric as M,
    spectrum as S,
    features as F,
    fast_plane,
    wide as W,
)

METHOD = "projected_appearance"


@dataclass(frozen=True)
class Prepared:
    pixels: np.ndarray
    orientation: np.ndarray
    estimated_offset: np.ndarray | None

    def initial(self, e):
        if not np.array_equal(self.pixels, e.pixels[0]) or not np.array_equal(
            self.orientation, e.rotations[0]
        ):
            raise ValueError("different first observation")
        return self.estimated_offset


def prepare(pixels, orientation):
    if (
        type(orientation) is not np.ndarray
        or orientation.shape != (3, 3)
        or orientation.dtype.kind != "f"
        or not np.isfinite(orientation).all()
        or orientation[2, 2] < 0.55
        or np.linalg.det(orientation) < 0.999999
        or not np.allclose(orientation.T @ orientation, np.eye(3), rtol=0.0, atol=1e-6)
    ):
        raise ValueError("unsupported first orientation")
    first = fast_plane.single(pixels, orientation)
    result = Prepared(pixels.copy(), orientation.copy(), first)
    for x in (result.pixels, result.orientation, first):
        if x is not None:
            x.flags.writeable = False
    return result


def projection(e, prepared=None):
    a = (
        fast_plane.single(e.pixels[0], e.rotations[0])
        if prepared is None
        else prepared.initial(e)
    )
    b = None if a is None else fast_plane.single(e.pixels[1], e.rotations[1])
    if b is None:
        return "unknown", None
    delta = 0.5 * (a + b)
    if np.any(abs(a - b) > [0.018, 0.018, 0.02]) or np.any(abs(delta) > 0.09):
        return "discordant", None
    if np.all(abs(delta) < [0.016, 0.016, 0.022]):
        return "close", None
    return "offset", A.adjusted(profile.load()[1], delta)


def scores(first, second):
    r = M.RADIUS
    first = M.Raster(first.detail[r:-r, r:-r], first.valid[r:-r, r:-r])
    n = int((first.valid * second.valid).sum())
    x, y = S.masked(first), S.masked(second)
    contrast = min(
        float(np.sqrt(np.sum(v**2) / max(1, np.sum(g.valid * S.window() ** 2))))
        for v, g in ((x, first), (y, second))
    )
    if n < M.MIN_POINTS or contrast < M.MIN_CONTRAST:
        return np.zeros((2 * W.HALF + 1,) * 2), 0.0, 0.0
    a, b = S.fourier(x), S.fourier(y)
    z = cv2.mulSpectrums(a, b, 0, conjB=True)
    e = (a[:, :, 0] ** 2 + a[:, :, 1] ** 2 + b[:, :, 0] ** 2 + b[:, :, 1] ** 2) * 0.5
    d = e + 0.025 * e.mean()
    correlation = cv2.idft(
        z / d[:, :, None], flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT
    ) / float((e / d).mean())
    idx = np.arange(-W.HALF, W.HALF + 1)
    return correlation[np.ix_(idx, idx)].astype(float), n, contrast


def local(score, n, c):
    crop = slice(W.HALF - M.RADIUS, W.HALF + M.RADIUS + 1)
    s = score[crop, crop]
    return M.peak(s, np.full_like(s, n), np.full_like(s, c))


def joint(e):
    (left, n, u), (right, m, v) = (scores(*views) for views in M.grids(e))
    mean = 0.5 * (left + right)
    registration = M.Registration(
        local(left, n, u), local(right, m, v), local(mean, min(n, m), min(u, v))
    )
    if min(left.max(), right.max(), mean.max()) <= 0:
        return registration, W.Proposal(np.zeros(2), 0.0, 0.0, 0.0, False)
    i, j, shift = W.peak(mean)
    best = float(mean[i, j])
    y, x = np.ogrid[: mean.shape[0], : mean.shape[1]]
    margin = best - max(0.0, float(mean[(x - j) ** 2 + (y - i) ** 2 >= 25].max()))
    diff = float(np.linalg.norm(W.peak(left)[2] - W.peak(right)[2]))
    boundary = bool(min(i, j, 2 * W.HALF - i, 2 * W.HALF - j) == 0)
    return registration, W.Proposal(shift, best, margin, diff, boundary)


@dataclass(frozen=True)
class Result:
    projection: str
    local_supported: bool
    local_credible: bool
    projected_supported: bool
    projected_credible: bool
    wide_reason: str
    retained_reason: str
    weight: float
    spectral: np.ndarray
    projected: np.ndarray
    selected: np.ndarray
    checked: np.ndarray
    retained: np.ndarray


def estimate(e, reader, prepared=None):
    if reader.method != METHOD:
        raise ValueError("requires frozen projected confidence model")
    e.check()
    status, adjusted = projection(e, prepared)
    nominal, proposal = joint(e)
    current = nominal if adjusted is None else S.match(M.grids(e, mount=adjusted))
    weight = (
        float(reader.fraction("appearance", F.vector(e, current)[None])[0])
        if F.present(current)
        else 0.0
    )
    selected = weight * current.both.shift
    check = W.confirm(e, proposal)
    accepted = F.accepted(nominal)
    veto = accepted and check.delta is not None
    extended = selected if check.delta is None else check.delta
    return Result(
        status,
        F.present(nominal),
        accepted,
        F.present(current),
        F.accepted(current),
        check.reason,
        "local_support" if veto else check.reason,
        weight,
        nominal.both.shift * F.present(nominal),
        current.both.shift * F.present(current),
        selected,
        extended,
        selected if veto else extended,
    )
