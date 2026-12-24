"""Optional C++17 observer backend. Install with tools/stereo_preview."""

from __future__ import annotations

import numpy as np

from .preview import Preview, directions
from .sensor import OFFSET, SCALE
from .tracks import geometry


class Native:
    """Explicit selection prevents a missing extension from changing a benchmark."""

    def __init__(self):
        import _stereo_preview

        self._camera = _stereo_preview.Projector(directions(), OFFSET, SCALE)
        self._sample = _stereo_preview.tracks

    def project(self, disparity):
        return Preview(*self._camera.project(disparity))

    def sample(self, field, path):
        if (
            not isinstance(path, np.ndarray)
            or path.ndim != 3
            or path.dtype != np.float32
            or path.shape[1:] != (20, 3)
            or not 1 <= len(path) <= 256
            or not np.isfinite(path).all()
        ):
            raise ValueError("invalid path batch")
        middle = path * 0.5
        middle[:, 1:] += path[:, :-1] * 0.5
        theta = middle[:, :, 2]
        frames = np.empty((len(path), 20, 4), np.float32)
        frames[:, :, :2] = middle[:, :, :2]
        frames[:, :, 2] = np.cos(theta)
        frames[:, :, 3] = np.sin(theta)
        return self._sample(field, geometry(), frames)
