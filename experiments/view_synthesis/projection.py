"""Reproject a source pixel along a calibrated epipolar ray."""

from __future__ import annotations
from dataclasses import dataclass

import numpy as np

from .conditions import rigid
from .samples import MAX_CORRECTION, MOTION, Surface


@dataclass(frozen=True)
class Query:
    uv: np.ndarray  # projected point at nominal disparity
    tangent: np.ndarray  # local derivative in px per disparity pixel
    rate: np.ndarray  # d(log(z_query/z_source)) / d(disparity)
    scale: np.ndarray  # z_query / z_source
    motion: np.ndarray  # inputs independent of query images
    visible: np.ndarray  # admitted for every offset in [-1, 1]

    def __len__(self):
        return len(self.uv)

    def subset(self, keep):
        return Query(
            *(
                v[keep]
                for v in (
                    self.uv,
                    self.tangent,
                    self.rate,
                    self.scale,
                    self.motion,
                    self.visible,
                )
            )
        )

    def at(self, delta):
        """Exact rational projection. NaN outside the jointly evaluable set."""
        e = np.broadcast_to(np.asarray(delta, np.float32), (len(self),))
        if not np.all(np.isfinite(e) & (np.abs(e) <= MAX_CORRECTION)):
            raise ValueError("disparity correction")
        fraction = np.divide(
            e, 1.0 + self.rate * e, out=np.zeros_like(e), where=self.visible
        )
        return np.where(
            self.visible[:, None], self.uv + self.tangent * fraction[:, None], np.nan
        )


def project(surface: Surface, query_from_source):
    """Derive all query inputs without seeing the target frame.

    With rho = (d + offset)/(f*B), q = R*ray + rho*t. Both the numerator
    and the denominator of pixel projection are affine in disparity. The
    two endpoints bound every point on the epipolar segment if q.z > 0.
    """
    m = rigid(query_from_source).astype(np.float32)
    cam = surface.camera
    c = np.array([cam.cx_px, cam.cy_px], dtype=np.float32)
    f = np.float32(cam.f_px)
    move = m[:3, 3] / np.float32(cam.f_px * cam.baseline_m)
    q = ((surface.xy - c) / f) @ m[:3, :2].T + m[:3, 2]
    q += (surface.d + cam.offset_px)[:, None] * move
    scale = q[:, 2]
    # Exclude a projection through or too close to the camera centre.
    front = scale - np.abs(move[2]) * MAX_CORRECTION > 0.15
    inv = np.divide(1.0, scale, out=np.zeros_like(scale), where=front)
    rate = move[2] * inv
    plane = q[:, :2] * inv[:, None]
    uv = plane * f + c
    tangent = (move[:2] - move[2] * plane) * (f * inv)[:, None]
    visible = front.copy()
    for e in (-MAX_CORRECTION, MAX_CORRECTION):
        p = uv + tangent * (e / (1.0 + e * rate))[:, None]
        visible &= (
            (p[:, 0] >= 0.001)
            & (p[:, 0] <= cam.width - 1.001)
            & (p[:, 1] >= 0.001)
            & (p[:, 1] <= cam.height - 1.001)
        )
    deriv = np.abs(np.sum(surface.features[:, 7:9] * tangent, axis=1))
    motion = np.column_stack(
        (
            tangent,
            np.linalg.norm(tangent, axis=1),
            deriv,
            np.clip(scale, 0.15, 4.0),
            np.linalg.norm(uv - surface.xy, axis=1),
        )
    ).astype(np.float32, copy=False)
    if motion.shape != (len(surface), len(MOTION)) or not np.isfinite(motion).all():
        raise ValueError("projection features")
    return Query(uv, tangent, rate, scale, motion, visible)


def sample(image, p):
    """Float32 bilinear interpolation at integer-centred pixel coordinates."""
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 2
        or image.dtype != np.uint8
        or not isinstance(p, np.ndarray)
        or p.ndim != 2
        or p.shape[1] != 2
        or not np.isfinite(p).all()
        or np.any(p < 0)
        or np.any(p >= [image.shape[1] - 1, image.shape[0] - 1])
    ):
        raise ValueError("image sample bounds")
    x = p[:, 0].astype(np.int32)
    y = p[:, 1].astype(np.int32)
    u = p[:, 0] - x.astype(np.float32)
    v = p[:, 1] - y.astype(np.float32)
    a = image[y, x] * (1.0 - u) + image[y, x + 1] * u
    b = image[y + 1, x] * (1.0 - u) + image[y + 1, x + 1] * u
    return (1.0 - v) * a + v * b
