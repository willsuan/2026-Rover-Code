"""Render the independent left and right observations of a synthetic panel."""

import cv2 as cv
import numpy as np

from ..clock import Stamp
from .keyboard import Panel, Pair, SIZE, LEVEL, MARKERS, CORNERS, KEYS, CAMERAS, project


def panel(seed):
    rng = np.random.default_rng(seed)
    rotation = (
        cv.Rodrigues(
            np.array([rng.uniform(-0.026, 0.026), 0.0, rng.uniform(-0.035, 0.035)])
        )[0]
        @ LEVEL
    )
    center = np.array(
        [
            rng.uniform(0.612, 0.628),
            rng.uniform(-0.012, 0.012),
            rng.uniform(0.487, 0.513),
        ]
    )
    return Panel(rotation, center)


def render_pair(
    board: Panel,
    seed: int,
    ms: int = 300,
    seq: int = 1,
    *,
    missing=False,
    swapped=False,
) -> Pair:
    rng = np.random.default_rng(seed + 889)
    d = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
    views = []
    for k, camera in enumerate(CAMERAS):
        im = np.full(SIZE[::-1], 196, np.uint8)

        def image_points(xy):
            return project(np.asarray([board.point(p) for p in xy]), camera)

        for letter, center in KEYS.items():
            poly = np.rint(image_points(center + 0.78 * CORNERS)).astype(np.int32)
            cv.fillConvexPoly(im, poly, 65)
            px, py = np.rint(image_points([center])[0]).astype(int)
            cv.putText(
                im,
                letter,
                (px - 5, py + 5),
                cv.FONT_HERSHEY_SIMPLEX,
                0.45,
                235,
                1,
                cv.LINE_AA,
            )
        for marker, center in MARKERS.items():
            if missing and marker == 23 and k == 1:
                continue
            name = marker
            if swapped and marker in (20, 21):
                name = 41 - marker
            tile = (
                cv.aruco.generateImageMarker(d, name, 144)
                if hasattr(cv.aruco, "generateImageMarker")
                else cv.aruco.drawMarker(d, name, 144)
            )
            dst = image_points(CORNERS + center)
            lo = np.floor(dst.min(0) - 3).astype(int)
            hi = np.ceil(dst.max(0) + 3).astype(int)
            w, h = map(int, hi - lo)
            if np.any(lo < 0) or np.any(hi > SIZE):
                raise ValueError("fixture_out_of_view")
            src = np.array([[0, 0], [144, 0], [144, 144], [0, 144]], np.float32) - 0.5
            mat = cv.getPerspectiveTransform(
                src, ((dst - lo + 0.5) * 4 - 0.5).astype(np.float32)
            )
            hi_res = cv.warpPerspective(
                tile, mat, (4 * w, 4 * h), flags=cv.INTER_LINEAR, borderValue=196
            )
            im[lo[1] : hi[1], lo[0] : hi[0]] = cv.resize(
                hi_res, (w, h), interpolation=cv.INTER_AREA
            )
        image = cv.GaussianBlur(im, (3, 3), 0.55)
        views.append(
            np.clip(
                image.astype(float) * rng.uniform(0.74, 1.0)
                + rng.normal(0, 1.4, im.shape),
                0,
                255,
            ).astype(np.uint8)
        )
    return Pair(*views, Stamp(1, ms, 1), Stamp(1, ms + 1, 1), seq, "panel-stereo-v1")
