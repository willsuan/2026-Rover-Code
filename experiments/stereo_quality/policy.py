"""Frozen per-pixel stereo reliability. No mechanism to create missing depth."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import cv2 as cv
import numpy as np

from .archives import sha
from .data import Images
from .features import COLUMNS, features
from .matcher import match, prepare

POLICIES = {"block": ("bm", "clahe"), "semi": ("three", "local7")}


def predict(images: Images, mode, *, worker=None, strips=False):
    if mode not in POLICIES:
        raise ValueError("stereo_policy")
    alg, contrast = POLICIES[mode]
    return match(prepare(images, contrast), alg, worker=worker, strips=strips)


def network(folder: Path):
    meta = json.loads((folder / "confidence.json").read_text())
    path = folder / "confidence.onnx"
    if (
        meta["model"] != sha(path)
        or meta["features"] != list(COLUMNS)
        or meta["scope"] != "offline-stereo-confidence"
        or set(meta["thresholds"]) != set(POLICIES)
        or not all(
            isinstance(v, (int, float)) and 0 < v < 1
            for v in meta["thresholds"].values()
        )
    ):
        raise ValueError("stereo_model")
    return cv.dnn.readNetFromONNX(str(path)), meta


def probability(net, x):
    if (
        x.ndim != 3
        or x.shape[2] != len(COLUMNS)
        or x.dtype != np.float32
        or not np.isfinite(x).all()
    ):
        raise ValueError("confidence_input")
    # Bound peak activation memory without changing the spatial field.
    flat = x.reshape(-1, len(COLUMNS))
    output = np.empty(len(flat), np.float32)
    for i in range(0, len(flat), 65536):
        part = flat[i : i + 65536]
        net.setInput(part)
        pred = net.forward().reshape(-1)
        if len(pred) != len(part):
            raise ValueError("confidence_shape")
        output[i : i + len(part)] = pred
    if not np.isfinite(output).all() or np.min(output) < 0 or np.max(output) > 1:
        raise ValueError("confidence_output")
    return output.reshape(x.shape[:2])


@dataclass(frozen=True)
class Estimate:
    axial_m: np.ndarray
    reliability: np.ndarray
    accepted: np.ndarray


def inspect(images, mode, net, meta):
    out = predict(images, mode)
    p = probability(net, features(images, out))
    p[~out.valid] = 0.0
    z = images.camera.axial(out.disparity)
    accepted = out.valid & np.isfinite(z) & (p >= meta["thresholds"][mode])
    z[~accepted] = np.nan
    return Estimate(z, p, accepted)


def screen(images, mode, model=None, *, worker=None, compact=None, strips=False):
    """Shadow estimates only. The classifier can remove reciprocal matches."""
    if compact is not None and model is None:
        raise ValueError("missing_compact_model")
    out = predict(images, mode, worker=worker, strips=strips)
    z = images.camera.axial(out.disparity)
    valid = out.valid & (out.error <= 1.0) & np.isfinite(z)
    p = np.full(out.valid.shape, np.nan, np.float32)
    if model is not None:
        net, meta = model
        cut = meta["thresholds"][mode]
        if compact is None:
            p = probability(net, features(images, out))
        else:
            p = compact.score(net, images, out, valid, cut)
        p[~valid] = np.nan
        valid &= p >= cut
    z[~valid] = np.nan
    return Estimate(z, p, valid)
