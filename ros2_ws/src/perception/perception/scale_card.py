"""Apparent size of one known, approximately face-on reference square."""

import cv2 as cv
import numpy as np

from .post_observation import Rejected, _refined


def card_width(gray: np.ndarray, marker_id: int) -> float:
    """Measure the projected edge in pixels. This is local to the card plane."""
    if (
        not isinstance(gray, np.ndarray)
        or gray.ndim != 2
        or gray.dtype != np.uint8
        or min(gray.shape) < 24
        or type(marker_id) is not int
        or not 0 <= marker_id < 50
    ):
        raise ValueError("expected mono8 and a 4x4-50 id")
    d = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
    if hasattr(cv.aruco, "ArucoDetector"):
        p = cv.aruco.DetectorParameters()
        # Keep nested candidates separate in textured scenes. One threshold
        # window was faster but sometimes missed a second, conflicting card.
        p.minMarkerDistanceRate = 0.03
        corners, ids, _ = cv.aruco.ArucoDetector(d, p).detectMarkers(gray)
    else:
        p = cv.aruco.DetectorParameters_create()
        p.minMarkerDistanceRate = 0.03
        corners, ids, _ = cv.aruco.detectMarkers(gray, d, parameters=p)
    if (
        ids is None
        or ids.size != 1
        or len(corners) != 1
        or int(ids.item()) != marker_id
    ):
        raise Rejected("missing_scale")
    try:
        quad, _ = _refined(gray, corners[0])
    except Rejected as exc:
        raise Rejected("scale_geometry") from exc
    sides = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
    if (
        not np.all(np.isfinite(sides))
        or min(sides) < 22
        or max(sides) > 1.16 * min(sides)
    ):
        raise Rejected("scale_geometry")
    return float(np.mean(sides))
