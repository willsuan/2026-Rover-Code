"""Conventional comparators on exactly the same measured cell grid."""

from __future__ import annotations

import numpy as np
import cv2
from . import features as f, predict as p


def neighborhood(values, k=3):
    """Same-area box sums with a zero border around each separate exposure."""
    if k not in (3, 5) or values.ndim != 3 or values.shape[1:] != f.PLAN:
        raise ValueError("neighborhood size")
    r = k // 2
    tile = np.pad(values.astype("f4", copy=False), ((0, 0), (r, r), (0, 0)))
    total = cv2.boxFilter(
        tile.reshape(-1, f.PLAN[1]),
        -1,
        (k, k),
        normalize=False,
        borderType=cv2.BORDER_CONSTANT,
    )
    return total.reshape(tile.shape)[:, r:-r]


def cluster(height, valid, threshold, minimum, grow):
    """Seed with coherent high returns and grow toward weaker nearby evidence."""
    high = (height >= threshold) & valid
    seeds = high & (neighborhood(high) >= minimum)
    near = neighborhood(seeds) > 0
    raised = seeds | (near & valid & (height >= 0.72 * threshold))
    if grow == "full":
        return near
    if grow == "holes":
        return raised | (~valid & (neighborhood(raised) >= 3))
    if grow != "weak":
        raise ValueError("unknown contour treatment")
    return raised


def original(previews):
    return cluster(previews[:, 0], previews[:, 1] >= 0.30, p.LIMIT, 4, "weak")


def source(layers, method):
    def channel(name):
        return layers[:, f.CHANNELS.index(name)].astype("f4")

    valid = channel("hits") > 0.1
    if method == "median":
        return f.HEIGHT_SCALE * channel("median"), valid
    if method == "upper":
        return f.HEIGHT_SCALE * channel("upper"), valid
    if method not in ("smooth3", "smooth5"):
        raise ValueError("unrecognized height estimate")
    width = int(method[-1])
    w = channel("hits")
    support = neighborhood(w, width)
    return (
        f.HEIGHT_SCALE
        * neighborhood(w * channel("median"), width)
        / np.maximum(support, 0.01),
        support >= 0.40,
    )


def candidates(layers):
    """Fixed grid of geometric rules. No fitted image representation."""
    for method in ("median", "upper", "smooth3", "smooth5"):
        z, valid = source(layers, method)
        for millimeters in (55, 65, 75, 82, 90, 100):
            for minimum in (2, 4, 6):
                for grow in ("weak", "holes", "full"):
                    yield (
                        dict(method=method, mm=millimeters, minimum=minimum, grow=grow),
                        cluster(z, valid, millimeters / 1000.0, minimum, grow),
                    )


def fit(d):
    if d.spec["part"] != "dev":
        raise ValueError("tune geometry on development only")
    y = d.height >= p.LIMIT
    if not y.any():
        raise ValueError("no positive cells on development")
    best = -1.0
    picked = None
    for cfg, raised in candidates(d.features):
        iou = float(np.sum(raised & y) / np.sum(raised | y))
        if iou > best:
            best = iou
            picked = cfg
    return dict(rule=picked, dev_iou=best)


def apply(layers, rule):
    z, valid = source(layers, rule["method"])
    raised = cluster(z, valid, rule["mm"] / 1000.0, rule["minimum"], rule["grow"])
    return raised, np.where(valid, z.clip(0.0, 0.20), 0.0)
