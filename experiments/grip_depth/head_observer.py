"""Fixed-shape CPU inference for paired head proposals, independent of contact."""

from __future__ import annotations

import cv2 as cv
import numpy as np

from rover_replay.records import parse, digest, finite


def score(logits):
    """Require both individual logits and the fused classifier to contribute."""
    z, a, b = np.moveaxis(np.asarray(logits), -1, 0)
    return np.minimum(z, (a + b) * 0.5) - 0.12 * np.abs(a - b)


class HeadObserver:
    def __init__(self, folder):
        raw = (folder / "head.onnx").read_bytes()
        index = parse((folder / "head.json").read_bytes())
        self.cutoff = index["cutoff"]
        if (
            index["scope"] != "synthetic-only"
            or index["format"] != "head-v1"
            or index["sha256"] != digest(raw)
            or not finite(self.cutoff)
            or self.cutoff < 1.0
        ):
            raise ValueError("paired classifier bundle")
        self.net = cv.dnn.readNetFromONNX(np.frombuffer(raw, dtype=np.uint8))
        self.net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv.dnn.DNN_TARGET_CPU)

    def evaluate(self, pair):
        if pair.dtype != np.uint8 or pair.shape != (2, 4, 40, 80):
            raise ValueError("paired head patch")
        self.net.setInput(pair.astype(np.float32) / 127.5 - 1.0)
        logits = self.net.forward()
        if logits.shape != (1, 3) or not np.isfinite(logits).all():
            raise ValueError("invalid logits")
        return logits[0].copy()
