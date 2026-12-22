"""Reliability features from rectified images and disparity, independent of labels."""

from __future__ import annotations
import cv2 as cv
import numpy as np

from .matcher import Match
from .data import Images

COLUMNS = (
    "lr_error",
    "lr_missing",
    "corr",
    "left_texture",
    "right_texture",
    "contrast_difference",
    "left_detail",
    "right_detail",
    "detail_error",
    "intensity_error",
    "normalized_error",
    "local_invalid",
    "median_residual",
    "disparity_scatter",
    "rounding",
    "roughness",
    "neighbors_error",
    "contrast_error",
)


def saturate(x, scale):
    return np.minimum(x * (1.0 / scale), 1.0)


def mean(x):
    return cv.blur(x, (7, 7))


def planes(images: Images, out: Match):
    if any(
        v.shape != images.camera.shape
        for v in (out.valid, out.disparity, out.error, images.left, images.right)
    ):
        raise ValueError("disparity_shape")
    if (
        not np.array_equal(out.valid, np.isfinite(out.disparity))
        or np.any(out.error < 0)
        or np.isnan(out.error).any()
    ):
        raise ValueError("disparity_values")
    # The remap uses rectified pixel coordinates with no calibration-offset
    # correction. The offset enters metric depth only.
    h, w = images.camera.shape
    yy, xx = np.indices((h, w), dtype=np.float32)
    valid = out.valid.astype(np.float32)
    d = np.where(out.valid, out.disparity, np.float32(0.0))
    rx = xx - d
    a = images.left.astype(np.float32)
    b = images.right.astype(np.float32)

    def warp(x):
        return cv.remap(x, rx, yy, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)

    right = warp(b)
    support = mean(valid)
    den = np.maximum(support, 1 / 49)

    def moments(x):
        mu = mean(x * valid) / den
        sd = np.sqrt(np.maximum(0.0, mean(x * x * valid) / den - mu * mu))
        return mu, sd

    am, sa = moments(a)
    bm, sb = moments(right)
    _, sd = moments(d)
    centered = mean(a * right * valid) / den - am * bm
    correlation = np.clip(centered / (sa * sb + 4.0), -1.0, 1.0)
    detail_a = a - mean(a)
    detail_b = warp(b - mean(b))
    abs_err = np.abs(detail_a - detail_b)
    norm_err = np.abs((a - am) / (sa + 3) - (right - bm) / (sb + 3))
    median = cv.medianBlur(d, 3)
    lr = saturate(out.error, 3.0)
    channels = (
        lr,
        (~np.isfinite(out.error)).astype(np.float32),
        (1.0 - correlation) * 0.5,
        saturate(sa, 48.0),
        saturate(sb, 48.0),
        np.abs(sa - sb) / (sa + sb + 3.0),
        saturate(np.abs(detail_a), 48.0),
        saturate(np.abs(detail_b), 48.0),
        saturate(abs_err, 48.0),
        saturate(cv.absdiff(a, right), 80.0),
        saturate(norm_err, 2.0),
        1 - support,
        saturate(np.abs(d - median), 2.0),
        saturate(sd, 4.0),
        2 * np.abs(d - np.rint(d)),
        mean(saturate(np.abs(d - median), 2.0) * valid) / den,
        mean(lr * valid) / den,
        mean(saturate(abs_err, 40.0) * valid) / den,
    )
    return channels


def features(images: Images, out: Match):
    h, w = images.camera.shape
    result = cv.merge(planes(images, out))
    if (
        result.shape != (h, w, len(COLUMNS))
        or result.dtype != np.float32
        or not np.isfinite(result).all()
    ):
        raise ValueError("invalid_features")
    return result


def conventional(x):
    """Two reference orderings. Smaller cycle error alone has many exact ties."""
    return dict(
        cycle=-x[:, :, 0] - 0.001 * x[:, :, 9],
        geometry=-(
            x[:, :, 0]
            + x[:, :, 2]
            + 0.35 * x[:, :, 11]
            + 0.35 * x[:, :, 13]
            + 0.4 * x[:, :, 17]
        ),
    )
