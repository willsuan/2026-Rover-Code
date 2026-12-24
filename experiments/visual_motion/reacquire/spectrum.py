"""Suppress repetitive texture before estimating the correlation peak."""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from . import metric as M


@lru_cache(maxsize=1)
def window():
    a = np.hanning(M.WIDTH)
    b = np.hanning(M.HEIGHT)
    w = np.sqrt(np.outer(b, a)).astype("f4")
    w.flags.writeable = False
    return w


def fourier(a):
    return cv2.dft(np.ascontiguousarray(a), flags=cv2.DFT_COMPLEX_OUTPUT)


def masked(a):
    # Smooth the boundary so the mask itself cannot create a sharp peak.
    w = cv2.GaussianBlur(a.valid, (0, 0), 2.5) * window()
    return a.detail * w


def whiten(first, second):
    r = M.RADIUS
    first = M.Raster(first.detail[r:-r, r:-r], first.valid[r:-r, r:-r])
    support = int((first.valid * second.valid).sum())
    x, y = masked(first), masked(second)
    contrast = min(
        float(np.sqrt(np.sum(t**2) / max(1, np.sum(mask.valid * window() ** 2))))
        for t, mask in ((x, first), (y, second))
    )
    zero = np.zeros((2 * r + 1, 2 * r + 1))
    if support < M.MIN_POINTS or contrast < M.MIN_CONTRAST:
        return zero, 0.0, 0.0
    a, b = fourier(x), fourier(y)
    # Shared symmetric normalization damps high-power periodic modes and
    # does not reward frequencies with almost no signal in one image.
    cross = cv2.mulSpectrums(a, b, 0, conjB=True)
    energy = (
        a[:, :, 0] ** 2 + a[:, :, 1] ** 2 + b[:, :, 0] ** 2 + b[:, :, 1] ** 2
    ) * 0.5
    denom = energy + 0.025 * energy.mean()
    norm = float((energy / denom).mean())
    spectrum = cross / denom[:, :, None]
    corr = cv2.idft(spectrum, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT) / norm
    k = np.arange(-r, r + 1)
    return corr[np.ix_(k, k)].astype(float), support, contrast


def match(grids):
    a, b = map(lambda pair: whiten(*pair), grids)

    def as_peak(s, n, t):
        return M.peak(s, np.full_like(s, n), np.full_like(s, t))

    return M.Registration(
        as_peak(*a),
        as_peak(*b),
        as_peak(0.5 * (a[0] + b[0]), min(a[1], b[1]), min(a[2], b[2])),
    )
