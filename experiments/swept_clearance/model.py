"""Small learned residuals used before departure.

The height network sees one rectified pair. These heads only receive
its output, the requested route and the measured starting pose. There
is no sensor feedback from later in the drive.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from rover_replay.records import canonical, digest, parse
from terrain_forecast.preview import X_MIN, Y_MIN, RES, ROWS, COLS
from corridor_study.paths import SAMPLES


FORMAT = "swept-residuals-1"
MORPHOLOGY = 30
MOTION = 9
THRESHOLD = 0.35


def components(risk, height):
    """Axis-aligned blocks in the parked frame, one per connected region.

    Retain moments of the soft contour in a one-cell halo to refine
    quantized edges. No region can add measured support to the camera.
    """
    if (
        risk.shape != (ROWS, COLS)
        or height.shape != (ROWS, COLS)
        or not np.isfinite(risk).all()
        or not np.isfinite(height).all()
        or risk.min() < 0
        or risk.max() > 1
    ):
        raise ValueError("invalid stereo surface")
    count, mask, stats, _ = cv2.connectedComponentsWithStats(
        (risk >= THRESHOLD).astype("u1")
    )
    for k in range(1, count):
        x, y, w, h, n = stats[k]
        if n < 5:
            continue
        rows, cols = np.nonzero(mask == k)
        low, top = np.percentile(height[rows, cols], [10, 90])
        raw = np.array(
            [
                X_MIN + RES * x,
                Y_MIN + RES * y,
                X_MIN + RES * (x + w),
                Y_MIN + RES * (y + h),
                top,
            ]
        )
        cx, cy = x + (w - 1) / 2, y + (h - 1) / 2
        r, c = max(0, y - 1), max(0, x - 1)
        weight = risk[r : y + h + 1, c : x + w + 1].astype(float)
        rr, cc = np.indices(weight.shape)
        weight /= weight.sum()

        def shape(axis, width):
            mean = np.sum(axis * weight)
            sigma = np.sqrt(np.sum((axis - mean) ** 2 * weight))
            skew = np.sum((axis - mean) ** 3 * weight) / max(0.3, sigma) ** 3
            return mean, np.sqrt(12.0) * sigma - width, skew

        # Convert the fitted width of a uniform interval back to cells.
        # Features span roughly unit scale before the ridge penalty.
        u = (X_MIN + RES * (x + w / 2) - 1.7) * 2
        v = (Y_MIN + RES * (y + h / 2)) * 2
        traits = np.array(
            [
                (w - 7) / 2,
                (h - 9) / 2,
                (n / (w * h) - 0.8) * 4,
                (top - 0.11) * 70,
                (top - low - 0.03) * 50,
                cols.mean() - cx,
                rows.mean() - cy,
                *shape(cc + c - cx, w),
                *shape(rr + r - cy, h),
            ]
        )
        yield raw, np.r_[1.0, u, v, u * v, traits, u * traits]


def motion_features(route, controls, measured):
    """All candidates share the requested goal and initial measurement."""
    n = len(controls)
    return np.column_stack(
        (
            np.ones(n),
            np.broadcast_to([route.offset, route.bow], (n, 2)),
            controls * 2,
            np.broadcast_to(measured * 100, (n, 3)),
        )
    )


@dataclass(frozen=True)
class Residuals:
    edges: np.ndarray
    tracking: np.ndarray

    def __post_init__(self):
        for v, shape in (
            (self.edges, (MORPHOLOGY, 5)),
            (self.tracking, (MOTION, SAMPLES, 2)),
        ):
            if v.shape != shape or not np.isfinite(v).all():
                raise ValueError("residual model shape or coefficients")
            v.flags.writeable = False

    @classmethod
    def load(cls, path, stereo_key):
        data = Path(path).read_bytes()
        doc = parse(data)
        if (
            data != canonical(doc) + b"\n"
            or doc["format"] != FORMAT
            or doc["selection"] != stereo_key
            or doc["predictor"] != digest(Path(__file__).read_bytes())
        ):
            raise ValueError("different residual model")
        return cls(
            np.array(doc["edges"], dtype=float),
            np.array(doc["tracking"], dtype=float),
        ), digest(data)

    def boxes(self, risk, height):
        """Clip corrections in the tails and preserve positive dimensions."""
        out = []
        for raw, features in components(risk, height):
            bounds = np.minimum(0.09, 0.35 * (raw[2:4] - raw[:2]))
            limit = np.r_[bounds, bounds, 0.020]
            values = raw + np.clip(features @ self.edges, -limit, limit)
            values[4] = np.clip(values[4], 0.082, 0.17)
            out.append(values)
        return np.array(out, dtype=float).reshape(-1, 5)

    def forecast(self, route, controls, measured, local):
        """Open-loop residual estimate over forward stations, not time."""
        x = motion_features(route, controls, measured)
        if local.shape != (len(controls), SAMPLES, 3):
            raise ValueError("nominal local paths")
        delta = x @ self.tracking.reshape(MOTION, -1)
        prediction = local.copy()
        prediction[:, :, 1:] += np.clip(
            delta.reshape(len(x), SAMPLES, 2), [-0.09, -0.16], [0.09, 0.16]
        )
        return prediction
