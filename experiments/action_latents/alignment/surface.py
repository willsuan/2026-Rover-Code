"""Estimate obstacle support in camera pixels. Use disparity only in this module."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

SHAPE = (32, 96)
MINIMUM = 0.20
START = 8
HEIGHT = 0.344


def grid():
    v, u = np.mgrid[-31:32:2, -95:96:2]
    return np.stack((np.ones_like(v), v / 31, u / 95), axis=-1)


GRID = grid().reshape(-1, 3)
GRID.flags.writeable = False


@dataclass(frozen=True)
class Map:
    raised: np.ndarray
    support: np.ndarray
    usable: np.ndarray


def sample(disparity):
    """Represent each 2 × 2 block with its nonzero mean and support."""
    n = len(disparity)
    if (
        disparity.dtype != np.uint16
        or disparity.shape != (n, 120, 192)
        or not 0 < n <= 64
    ):
        raise ValueError("expected one to 64 raw stereo maps")
    patch = disparity[:, 2 * START : 2 * (START + SHAPE[0])].reshape(
        n, SHAPE[0], 2, 96, 2
    )
    keep = (patch > 0) & (patch < 800)
    count = keep.sum((2, 4), dtype=np.int32)
    mean = (patch * keep).sum((2, 4), dtype=np.float64) / np.maximum(count, 1)
    return mean.reshape(n, -1), count.reshape(n, -1) * 0.25


def project(disparity):
    """Robust plane fit in inverse depth. Never use pixels as metre-scale truth."""
    values, weight = sample(disparity)
    n = len(values)
    good = (weight.mean(1) > MINIMUM) & (
        ((weight > 0).reshape(n, *SHAPE).mean(axis=1) > 0.10).mean(1) > 0.90
    )
    yy, xx = np.triu_indices(3)
    basis = GRID[:, yy] * GRID[:, xx]
    w = weight.copy()
    for cap in (32.0, 16.0, 12.0, 9.0):
        gram = np.zeros((n, 3, 3), dtype=float)
        gram[:, yy, xx] = gram[:, xx, yy] = w @ basis
        vector = (values * w) @ GRID
        fit = np.linalg.solve(gram + np.eye(3) * 1e-7, vector[..., None])[..., 0]
        plane = fit @ GRID.T
        residual = values - plane
        # Keep near-ground points and progressively downweight step tops.
        w = weight / (1 + np.square(residual / cap))
    good &= (
        (w.mean(1) > 0.11)
        & (fit[:, 1] > 78)
        & (fit[:, 1] < 208)
        & (np.abs(fit[:, 2]) < 46)
    )
    height = HEIGHT * residual / np.maximum(values, 24)
    # Do not treat distant, unsupported samples as evidence for flat ground.
    support = weight * (plane > 80) * (plane < 465) * good[:, None]
    raised = np.where(support > 0, np.clip((height - 0.027) / 0.043, 0, 1), 0.0)
    return Map(
        raised.reshape(n, *SHAPE).astype("<f4"),
        support.reshape(n, *SHAPE).astype("<f4"),
        good,
    )


def reduce_blocks(image):
    if image.ndim != 3 or image.shape[1:] != SHAPE:
        raise ValueError("common camera grid required")
    return image.reshape(len(image), 16, 2, 48, 2).mean((2, 4))


def soften(scene):
    """Remove isolated stereo returns without assigning zero height to voids."""
    p, w = scene.raised, scene.support
    vote = (p > 0.35).astype(np.float32)
    moat = np.pad(vote, ((0, 0), (1, 1), (1, 1)))
    neighbours = sum(
        moat[:, i : i + 32, j : j + 96] for i in range(3) for j in range(3)
    )
    visible = reduce_blocks(w)
    mass = reduce_blocks(w * p * np.clip((neighbours - 1.0) / 3.0, 0, 1))
    raised = mass / np.maximum(visible, 0.01)
    return Map(raised, visible, scene.usable)
