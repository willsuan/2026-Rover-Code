"""Reference block matching and semi-global disparity with native-pixel checks."""

from __future__ import annotations
from dataclasses import dataclass
import cv2 as cv
import numpy as np

from .data import Images, Stereo


@dataclass(frozen=True)
class Match:
    disparity: np.ndarray
    valid: np.ndarray
    # Left-right residual in pixels. A missing reciprocal match is infinity.
    error: np.ndarray


MODES = ("raw", "equal", "clahe", "rank", "local7", "local17")


def normalize(g, mode):
    if mode == "raw":
        return g
    if mode == "equal":
        return cv.equalizeHist(g)
    if mode == "clahe":
        return cv.createCLAHE(3.0, (10, 10)).apply(g)
    if mode == "rank":
        border = cv.copyMakeBorder(g, 2, 2, 2, 2, cv.BORDER_REPLICATE)
        rank = np.zeros_like(g)
        h, w = g.shape
        for a in range(5):
            for b in range(5):
                rank += g > border[a : a + h, b : b + w]
        return rank * 10
    if mode not in ("local7", "local17"):
        raise ValueError("unknown_normalization")
    k = 7 if mode == "local7" else 17
    f = g.astype(np.float32)
    mu = cv.blur(f, (k, k))
    sd = np.sqrt(np.maximum(cv.blur(f * f, (k, k)) - mu * mu, 0) + 16)
    return np.clip(128 + (f - mu) * (44 / sd), 0, 255).astype(np.uint8)


def prepare(images, mode):
    return Images(
        images.camera, normalize(images.left, mode), normalize(images.right, mode)
    )


def disparity(left, right, span, algorithm):
    if algorithm == "bm":
        model = cv.StereoBM_create(numDisparities=span, blockSize=15)
        model.setUniquenessRatio(5)
    elif algorithm in ("sgbm", "three"):
        mode = (
            cv.STEREO_SGBM_MODE_SGBM_3WAY
            if algorithm == "three"
            else cv.STEREO_SGBM_MODE_SGBM
        )
        model = cv.StereoSGBM_create(
            minDisparity=0,
            numDisparities=span,
            blockSize=5,
            P1=8 * 25,
            P2=32 * 25,
            disp12MaxDiff=1,
            preFilterCap=31,
            uniquenessRatio=3,
            speckleWindowSize=0,
            speckleRange=1,
            mode=mode,
        )
    else:
        raise ValueError("matcher")

    # Preserve support near x=0 when the actual disparity is much less than
    # the largest candidate. Discard out-of-frame correspondences below.
    def pad(a):
        return cv.copyMakeBorder(a, 0, 0, span, 0, cv.BORDER_REPLICATE)

    raw = model.compute(pad(left), pad(right))
    return raw[:, span:].astype(np.float32) * (1 / 16)


def _strips(images, span, worker):
    # Block radius 7 plus prefilter neighborhood. Even origins preserve
    # paired-row gradient handling, including the final row of odd heights.
    cut = 2 * (images.camera.height // 4)
    extra = 10
    a, b = images.left, images.right
    c, d = cv.flip(b, 1), cv.flip(a, 1)
    high = slice(0, cut + extra)
    low = slice(cut - extra, None)
    jobs = [
        worker.submit(disparity, x[z], y[z], span, "bm")
        for x, y, z in ((c, d, high), (a, b, low), (c, d, low))
    ]
    top = disparity(a[high], b[high], span, "bm")
    right, bottom, last = [job.result() for job in jobs]
    return (
        np.vstack((top[:cut], bottom[extra:])),
        cv.flip(np.vstack((right[:cut], last[extra:])), 1),
    )


def match(
    images: Images,
    algorithm="three",
    *,
    cap=192,
    reciprocal=True,
    worker=None,
    strips=False,
):
    camera = images.camera
    if not isinstance(camera, Stereo) or any(
        not isinstance(x, np.ndarray) or x.dtype != np.uint8 or x.shape != camera.shape
        for x in (images.left, images.right)
    ):
        raise ValueError("stereo_frames")
    if type(cap) is not int or not 16 <= cap <= 256 or cap % 16:
        raise ValueError("disparity_budget")
    span = min(cap, ((camera.span + 15) // 16) * 16)

    def other():
        reverse = disparity(
            cv.flip(images.right, 1), cv.flip(images.left, 1), span, algorithm
        )
        return cv.flip(reverse, 1)

    if strips:
        if worker is None or not reciprocal or algorithm != "bm":
            raise ValueError("strips_require_reciprocal_block_worker")
        d, back = _strips(images, span, worker)
    else:
        remote = worker.submit(other) if reciprocal and worker is not None else None
        d = disparity(images.left, images.right, span, algorithm)
        if reciprocal:
            back = remote.result() if remote is not None else other()
    x = np.arange(camera.width, dtype=np.float32)[None, :] - d
    valid = (x >= 0) & (d >= 0) & (d + camera.offset_px > 0)
    if reciprocal:
        # Nearest-neighbor lookup avoids averaging across two depth layers.
        j = np.clip(np.rint(x).astype(np.int32), 0, camera.width - 1)
        check = np.take_along_axis(back, j, axis=1)
        err = cv.absdiff(d, check)
        err[~valid | (check < 0) | (check + camera.offset_px <= 0)] = np.inf
    else:
        err = np.full(camera.shape, np.inf, np.float32)
    d[~valid] = np.nan
    return Match(d, valid, err)
