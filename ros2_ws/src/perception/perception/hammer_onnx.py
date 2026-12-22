"""
Explicit CPU adapter for the team's pinned, single-class hammer export.

One fixed 640-pixel square input. Validate the model bytes, channel order,
letterbox and output contract. No automatic fallback or downloads.
"""

from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

import cv2 as cv
import numpy as np

MODEL_SHA256 = 'ca01006a941afbfe7919d4b108211c439398d0449e4d156bf75ecc3ccd6921a3'
SIZE = 640


class ImageMap(NamedTuple):
    width: int
    height: int
    resized_w: int
    resized_h: int
    left: int
    top: int


class Box(NamedTuple):
    # Same read-only view used by the existing publication callback.
    conf: tuple
    cls: tuple
    xyxy: tuple


class Result(NamedTuple):
    boxes: list


def letterbox(bgr):
    """Resize without stretching and preserve the exact integer padding."""
    if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3 or not bgr.size:
        raise ValueError('expected a nonempty uint8 BGR frame')
    h, w = bgr.shape[:2]
    ratio = SIZE / max(w, h)
    rw, rh = max(1, round(w*ratio)), max(1, round(h*ratio))
    left, top = (SIZE-rw)//2, (SIZE-rh)//2
    resized = cv.resize(bgr, (rw, rh), interpolation=cv.INTER_LINEAR)
    if rh != SIZE or rw != SIZE:
        resized = cv.copyMakeBorder(resized, top, SIZE-rh-top, left, SIZE-rw-left,
                                    cv.BORDER_CONSTANT, value=(114, 114, 114))
    blob = cv.dnn.blobFromImage(resized, 1./255, (SIZE, SIZE), swapRB=True)
    return blob, ImageMap(w, h, rw, rh, left, top)


def decode(raw, transform, threshold):
    """Read centre-xy, width, height and one probability. Suppress duplicate boxes."""
    if (raw.shape != (1, 5, 8400) or raw.dtype != np.float32
            or not np.isfinite(raw).all() or not 0. <= threshold <= 1.):
        raise ValueError('unexpected model output or confidence threshold')
    scores = raw[0, 4]
    if (scores < 0).any() or (scores > 1).any():
        raise ValueError('invalid model score')
    rows = raw[0].T[scores > threshold]
    if not len(rows):
        return Result([])
    if (rows[:, 2:4] <= 0).any():
        raise ValueError('invalid box dimensions')
    w, h, rw, rh, left, top = transform
    # Exact inverse of the horizontal and vertical resize, including rounding.
    centers = rows[:, :2].astype(np.float64) - [left, top]
    radii = rows[:, 2:4].astype(np.float64) * .5
    scale = np.array([w/rw, h/rh])
    start = np.clip((centers-radii)*scale, 0., [w, h])
    end = np.clip((centers+radii)*scale, 0., [w, h])
    keep = (end > start).all(axis=1)  # Exclude detections confined to padding.
    if not keep.any():
        return Result([])
    start, end = start[keep], end[keep]
    conf = rows[keep, 4].tolist()
    rectangles = np.concatenate([start, end-start], axis=1).tolist()
    indices = np.asarray(cv.dnn.NMSBoxes(rectangles, conf, 0., .7)).reshape(-1)
    if len(indices) > 300:
        raise ValueError('unexpected detection count')
    coords = np.concatenate([start, end], axis=1).tolist()
    return Result([Box((conf[i],), (0,), (tuple(coords[i]),)) for i in indices])


class HammerOnnx:
    """Use only in a single-threaded executor or with one instance per worker."""

    def __init__(self, filename):
        data = Path(filename).read_bytes()
        if sha256(data).hexdigest() != MODEL_SHA256:
            raise ValueError('unreviewed hammer ONNX export')
        self.net = cv.dnn.readNetFromONNX(np.frombuffer(data, dtype=np.uint8))
        self.net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv.dnn.DNN_TARGET_CPU)

    def __call__(self, image, *, imgsz, conf, verbose=False):
        if imgsz != SIZE:
            raise ValueError('expected a 640-pixel input')
        blob, transform = letterbox(image)
        self.net.setInput(blob)
        return [decode(self.net.forward(), transform, conf)]
