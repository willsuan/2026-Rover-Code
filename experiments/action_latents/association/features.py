"""Score a registration surface at one measured motion trace.

No images before or after this history, extra comparison examples, steering
goals or disparities are needed when checking a single start.
"""

from __future__ import annotations
import numpy as np
from . import motion

NAMES = ("peak", "gap", "contrastive")
CHANNELS = (
    "best",
    "zero",
    "average",
    "spread",
    "runner_up",
    "local",
    "nearest_loss",
    "soft",
    "medium",
    "tight",
    "broad",
    "scaled",
    "delta_forward",
    "delta_yaw",
    "yaw_magnitude",
    "travel_magnitude",
    "peak_strength",
    "peak_motion",
    "concentration",
)


def compare(observed, measured, *, wheels):
    """One aligned pair per row. Missing wheel rates marginalize over travel."""
    grid = motion.projection().motions
    if (
        type(wheels) is not bool
        or observed.ndim != 3
        or not len(observed)
        or observed.shape[1:] != (3, len(grid))
        or observed.dtype != np.float32
        or measured.shape != (len(observed), 3, 2)
        or measured.dtype != np.float32
        or not np.isfinite(observed).all()
        or np.max(abs(observed)) > 1.0001
        or not np.isfinite(measured).all()
        or np.max(abs(measured)) > 4.01
    ):
        raise ValueError("camera and rate compatibility")
    n = len(observed)
    flat = observed.reshape(n * 3, -1)
    m = measured.reshape(n * 3, 2)
    from_winner = grid[flat.argmax(-1)] - m
    turn = np.abs(from_winner[:, 1])
    travel = np.abs(from_winner[:, 0]) * float(wheels)
    d_yaw = (grid[:, 1] - m[:, 1, None]) / 0.012
    d_forward = (grid[:, 0] - m[:, 0, None]) / 0.028 if wheels else 0.0
    distance = d_yaw**2 + d_forward**2
    best = flat.max(-1)
    lowest = distance.min(-1)
    near = np.where(distance < lowest[:, None] + 0.0001, flat, -2.0).max(-1)
    dx = np.abs(grid[:, 0] - grid[flat.argmax(-1), 0, None])
    dy = np.abs(grid[:, 1] - grid[flat.argmax(-1), 1, None])
    rival = np.where((dx > 0.039) | (dy > 0.019), flat, -2.0).max(-1)
    spread = flat.std(-1)
    mean = flat.mean(-1)

    def penalty(k):
        return best - (flat - k * distance).max(-1)

    def mass(scale):
        return np.exp((flat - best[:, None]) * scale)

    likelihood = mass(30.0)
    aligned = np.exp(-distance * 0.5)
    area = aligned.sum(1)
    concentration = likelihood.sum(1)
    local = (likelihood * aligned).sum(1) / np.maximum(area, 1e-6)
    # The primary simple score retains the loss from the best sensor-compatible
    # peak, including a small sub-grid quantization penalty.
    gap = penalty(0.12)
    medium = penalty(0.05)
    winner = np.hypot(15 * travel, 10 * turn)
    columns = np.stack(
        (
            best,
            flat[:, len(grid) // 2],
            mean,
            spread,
            best - rival,
            local,
            best - near,
            penalty(0.008),
            medium,
            gap,
            penalty(0.02),
            medium / (spread + 0.02),
            travel,
            turn,
            np.abs(m[:, 1]),
            np.abs(m[:, 0]) * float(wheels),
            (best - mean) / (spread + 0.01),
            winner,
            concentration,
        ),
        axis=-1,
    )
    return columns.reshape(n, 3, len(CHANNELS)).astype("<f4")


def simple(features):
    if (
        features.ndim != 3
        or features.shape[1:] != (3, len(CHANNELS))
        or not np.isfinite(features).all()
    ):
        raise ValueError("comparison features")
    return {
        "peak": np.linalg.norm(
            features[..., CHANNELS.index("peak_motion")].astype(float), axis=1
        ),
        "gap": features[..., CHANNELS.index("tight")].mean(1, dtype=float),
    }


def closest(measured):
    """Hard diagnostic assignment. No matched identities. Donors may repeat."""
    if (
        measured.ndim != 3
        or measured.shape[1:] != (3, 2)
        or len(measured) < 2
        or not np.isfinite(measured).all()
    ):
        raise ValueError("expected several motion traces")
    cost = (((measured[:, None] - measured[None]) * [15.0, 10.0]) ** 2).sum((2, 3))
    np.fill_diagonal(cost, np.inf)
    return cost.argmin(1)
