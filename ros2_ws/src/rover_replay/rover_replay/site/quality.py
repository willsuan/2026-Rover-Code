"""Quality checks for a level, rectified reference camera and inert scale card."""

from __future__ import annotations
import math
import cv2 as cv
import numpy as np

from ..records import finite, natural, identifier

AZIMUTHS = {"north": 0.0, "east": 90.0, "south": 180.0, "west": 270.0}
VIEWS = (*AZIMUTHS, "detail")
ROLES = (*VIEWS, "fix", "ambient")


def valid_camera(info):
    if set(info) != {
        "camera",
        "version",
        "hfov_deg",
        "marker_id",
        "edge_m",
        "geometry",
        "width",
        "height",
    }:
        raise ValueError("camera_fields")
    identifier(info["camera"])
    identifier(info["version"])
    natural(info["width"], 160, 4096)
    natural(info["height"], 100, 3072)
    natural(info["marker_id"], 0, 49)
    if (
        not finite(info["hfov_deg"], info["edge_m"])
        or not 15.0 <= info["hfov_deg"] <= 130.0
        or not 0.005 <= info["edge_m"] <= 1.0
        or info["geometry"] != "level-rectified"
    ):
        raise ValueError("camera_geometry")


def delta(a, b):
    return abs(math.remainder(a - b, 360.0))


def photo(data, role, info, heading, reference):
    image = cv.imdecode(
        np.frombuffer(data, np.uint8), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION
    )
    if image is None or image.shape[:2] != (info["height"], info["width"]):
        raise ValueError("camera_shape")
    flags = []
    if role in AZIMUTHS:
        if (
            not finite(heading, reference)
            or not 0 <= heading < 360
            or not 0 <= reference < 360
        ):
            flags.append("missing_heading")
        elif delta(AZIMUTHS[role], heading) > 10.0 or delta(heading, reference) > 4.0:
            flags.append("heading_disagreement")
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    # The scale card near an edge must not make an otherwise blank scene pass.
    h, w = gray.shape
    middle = gray[h // 5 : 4 * h // 5, w // 5 : 4 * w // 5]
    score = float(cv.Laplacian(middle, cv.CV_32F).var())
    clipped = float(np.mean((gray < 6) | (gray > 249)))
    if score < 42.0:
        flags.append("low_detail")
    if clipped > 0.12 or not 32.0 <= float(gray.mean()) <= 223.0:
        flags.append("exposure")
    d = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
    if hasattr(cv.aruco, "ArucoDetector"):
        corners, ids, _ = cv.aruco.ArucoDetector(d).detectMarkers(gray)
    else:
        corners, ids, _ = cv.aruco.detectMarkers(gray, d)
    apparent = None
    if ids is None or ids.size != 1 or int(ids.flatten()[0]) != info["marker_id"]:
        flags.append("missing_scale")
    else:
        quad = corners[0].reshape(4, 2)
        sides = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
        if min(sides) < 22 or max(sides) > 1.16 * min(sides):
            flags.append("scale_geometry")
        else:
            apparent = info["edge_m"] / float(np.mean(sides))
    return image, dict(
        laplacian=score, clipped=clipped, card_m_per_px=apparent, flags=flags
    )


def panorama(images, info):
    """Project calibrated, level images at one optical center onto a cylinder.

    Heading increases clockwise. Elevation goes up. This preview cannot correct
    parallax, lens distortion, pitch or movement between exposures.
    """
    if set(images) != set(AZIMUTHS):
        return None
    w, h = info["width"], info["height"]
    hfov = math.radians(info["hfov_deg"])
    f = (w - 1) * 0.5 / math.tan(hfov * 0.5)
    width, height = 1536, 252
    theta = 2.0 * np.pi * np.arange(width) / width
    # Preserve full vertical overlap at a sector edge.
    limit = math.atan2((h - 1) * 0.48 * math.cos(hfov * 0.5), f)
    phi = np.linspace(-limit, limit, height)
    rgb = np.zeros((height, width, 3), np.float32)
    weights = np.zeros(width, np.float32)
    for role in AZIMUTHS:
        image, bearing = images[role]
        angle = (theta - np.deg2rad(bearing) + np.pi) % (2 * np.pi) - np.pi
        keep = abs(angle) < hfov * 0.5
        if not np.any(keep):
            return None
        a = angle[keep]
        xs = (w - 1) * 0.5 + f * np.tan(a)
        yy = (h - 1) * 0.5 + f * np.tan(phi[:, None]) / np.cos(a)
        xx = np.broadcast_to(xs, yy.shape)
        patch = cv.remap(
            image, xx.astype(np.float32), yy.astype(np.float32), cv.INTER_LINEAR
        )
        weight = np.minimum(1.0, (hfov * 0.5 - abs(a)) / 0.13).astype(np.float32)
        rgb[:, keep, :] += patch * weight[None, :, None]
        weights[keep] += weight
    if min(weights) < 0.05:
        return None
    return np.clip(np.rint(rgb / weights[None, :, None]), 0, 255).astype(np.uint8)


def encode(image):
    ok, data = cv.imencode(".png", image)
    if not ok:
        raise ValueError("encoding")
    return data.tobytes()
