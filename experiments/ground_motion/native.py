"""Optional C++17 interpolation and image derivatives on the nominal image crop."""

from __future__ import annotations
import numpy as np
from . import plane


class Native(plane.Geometry):
    def __init__(self, mount):
        import _ground_alignment as fast

        super().__init__(mount)
        c = self.cam
        if (c.shape, c.f_px, c.cx_px, c.cy_px) != ((120, 192), 109.0, 95.25, 59.25):
            raise ValueError("unsupported native camera geometry")
        self._fast = fast

    def search(self, a, J, gain, guide=None):
        offsets = plane.grid()
        if guide is not None:
            if guide.shape != (3,) or not np.isfinite(guide).all():
                raise ValueError("invalid motion guide")
            offsets = np.vstack([offsets, guide])
        scores = self._fast.search(a.points, a.intensity, a.gradient, J, offsets, gain)
        zero = scores[len(plane.grid()) // 2]
        if guide is not None:
            norm = ((offsets - guide) / [0.034, 0.016, 0.016]) ** 2
            scores += 0.10 * (1.0 - np.exp(-norm.sum(1) * 0.5))
        best = int(np.argmin(scores))
        far = np.linalg.norm(offsets - offsets[best], axis=-1) > 0.046
        return offsets[best], float(zero), float(scores[far].min() - scores[best])

    def residuals(self, frame, matrix, dx, gain, reverse):
        a, b = self._fast.terms(
            frame.points, frame.intensity, frame.gradient, matrix, dx, gain, reverse
        )
        if len(a) < 100:
            raise plane.Lost("ground support")
        return a, b
