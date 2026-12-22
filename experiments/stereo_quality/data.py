"""Read rectified views and reference disparities in native pixel coordinates."""

from __future__ import annotations
from dataclasses import dataclass
import json
import math
from pathlib import Path

import cv2 as cv
import numpy as np
from .archives import FILES, SPLITS, sha


@dataclass(frozen=True)
class Stereo:
    width: int
    height: int
    f_px: float
    cx_px: float
    cy_px: float
    offset_px: float
    baseline_m: float
    span: int

    def __post_init__(self):
        if (
            not all(type(i) is int for i in (self.width, self.height, self.span))
            or not (
                128 <= self.width <= 2048
                and 80 <= self.height <= 1536
                and 1 <= self.span <= self.width
            )
            or not all(
                type(v) in (int, float) and math.isfinite(v)
                for v in (
                    self.f_px,
                    self.cx_px,
                    self.cy_px,
                    self.offset_px,
                    self.baseline_m,
                )
            )
            or not 10 < self.f_px < 10000
            or not 0 <= self.cx_px + self.offset_px < self.width
            or not 0.01 <= self.baseline_m < 2.0
            or not (0 <= self.cx_px < self.width and 0 <= self.cy_px < self.height)
        ):
            raise ValueError("unsupported_calibration")

    @property
    def shape(self):
        return self.height, self.width

    def axial(self, disparity):
        d = np.asarray(disparity, dtype=np.float32)
        denom = d + self.offset_px
        ok = np.isfinite(d) & (d >= 0) & (denom > 0)
        return np.divide(
            self.f_px * self.baseline_m, denom, out=np.full_like(d, np.nan), where=ok
        )

    @classmethod
    def read(cls, text: str):
        fields = {}
        for line in text.strip().splitlines():
            name, _, raw = line.partition("=")
            name = name.strip()
            if name in fields or not raw:
                raise ValueError("stereo_metadata")
            fields[name] = raw.strip()

        if (
            not {"cam0", "cam1", "doffs", "baseline", "width", "height", "ndisp"}
            <= fields.keys()
        ):
            raise ValueError("missing_stereo_metadata")

        def matrix(s):
            v = np.asarray(
                [[float(k) for k in line.split()] for line in s.strip("[]").split(";")]
            )
            if (
                v.shape != (3, 3)
                or not np.isfinite(v).all()
                or not np.allclose(
                    v,
                    [[v[0, 0], 0, v[0, 2]], [0, v[0, 0], v[1, 2]], [0, 0, 1]],
                    rtol=0.0,
                    atol=0.005,
                )
            ):
                raise ValueError("rectified_camera")
            return v

        a, b = matrix(fields["cam0"]), matrix(fields["cam1"])
        offset = float(fields["doffs"])
        if (
            abs(a[0, 0] - b[0, 0]) > 0.01
            or abs(a[1, 2] - b[1, 2]) > 0.01
            or abs(b[0, 2] - a[0, 2] - offset) > 0.01
        ):
            raise ValueError("rectification")
        return cls(
            int(fields["width"]),
            int(fields["height"]),
            float(a[0, 0]),
            float(a[0, 2]),
            float(a[1, 2]),
            offset,
            float(fields["baseline"]) * 0.001,
            int(fields["ndisp"]),
        )


def pfm(raw, shape):
    # The published maps encode disparities as direct pixel samples.
    # Using an image decoder's intensity normalization changes their units.
    kind, size, scale, values = raw.split(b"\n", 3)
    dims = tuple(int(n) for n in size.split())
    scale = float(scale)
    if (
        kind != b"Pf"
        or dims != tuple(reversed(shape))
        or not math.isfinite(scale)
        or not scale
        or len(values) != 4 * math.prod(shape)
    ):
        raise ValueError("pfm_header")
    pixels = np.frombuffer(values, dtype="<f4" if scale < 0 else ">f4").reshape(shape)
    return np.array(pixels[::-1], dtype=np.float32, order="C", copy=True)


@dataclass(frozen=True)
class Images:
    camera: Stereo
    left: np.ndarray
    right: np.ndarray

    def __post_init__(self):
        if not isinstance(self.camera, Stereo) or any(
            not isinstance(v, np.ndarray)
            or v.dtype != np.uint8
            or v.shape != self.camera.shape
            for v in (self.left, self.right)
        ):
            raise ValueError("stereo_frames")


@dataclass(frozen=True)
class Labels:
    disparity: np.ndarray
    evaluable: np.ndarray
    visible: np.ndarray


def read(root: Path, name: str):
    meta = json.loads((root / "manifest.json").read_text())
    if not any(name in group for group in SPLITS.values()) or any(
        sha(root / name / key) != meta["files"][f"{name}/{key}"] for key in FILES
    ):
        raise ValueError("stereo_source")
    folder = root / name
    camera = Stereo.read((folder / "calib.txt").read_text())

    def image(key):
        gray = cv.imread(str(folder / key), cv.IMREAD_GRAYSCALE)
        if gray is None or gray.shape != camera.shape or gray.dtype != np.uint8:
            raise ValueError("missing_frame")
        return gray

    images = Images(camera, image("im0.png"), image("im1.png"))
    d = pfm((folder / "disp0GT.pfm").read_bytes(), camera.shape)
    mask = image("mask0nocc.png")
    if not np.isin(mask, (0, 128, 255)).all():
        raise ValueError("unknown_mask")
    valid = np.isfinite(d) & (d >= 0) & ((d + camera.offset_px) > 0)
    return images, Labels(d, valid, valid & (mask == 255))
