"""Synthetic-only per-ray rendering of the simulated bench.

The bulk and scalar ray APIs can disagree at oblique box edges in the pinned
fixture. Use scalar intersections consistently for depth and auxiliary images.
Geometry IDs stay in this module or the auxiliary image renderer.
"""

from __future__ import annotations

import mujoco as mj
import numpy as np
from optical_release import instrument as I


def cast(model, snapshot, origin, directions):
    unit = directions.reshape(-1, 3)
    distances = np.empty(len(unit), np.float64)
    labels = np.empty(len(unit), np.int32)
    label = np.empty(1, np.int32)
    scalar = mj.mj_ray
    for i, ray in enumerate(unit):
        distances[i] = scalar(model, snapshot, origin, ray, None, 1, -1, label)
        labels[i] = label[0]
    return distances, labels


def axial(model, snapshot, beam):
    origin, directions, norms = beam
    distance, _ = cast(model, snapshot, origin, directions)
    z = (distance / norms).reshape(160, 160)
    return np.where((z > 0.20) & (z < 2.0), z, np.nan)


def expose(sim, window, cameras, seed, style):
    if len(window) != I.WINDOW:
        return None
    blank = np.zeros((160, 160, 3), np.uint8)
    out = []
    for j, camera in enumerate(cameras):
        beam = I.rays(camera)
        frames = []
        for i, (_, data) in enumerate(window):
            clean = axial(sim.model, data, beam)
            measured = I.scene._readout(blank, clean, style, seed, j, 50 + i)
            frames.append(measured.depth)
        out.append(frames)
    return np.asarray(out, np.float32)
