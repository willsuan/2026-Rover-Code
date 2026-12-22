"""Paired virtual tools, projected into a small rectified pinhole stereo crop.

Geometry determines depth, visibility and labels. The observer receives only
RGB, noisy axial metres and intrinsics. No graphics or network service.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2 as cv
import numpy as np

N = 160
F = 178.0
CX = (N - 1) * 0.5
DISTORTIONS = ("clear", "gravel", "dim", "holes", "glare", "steep")
KNOWN = ("empty", "rod", "mallet", "spade", "bar", "block")
UNSEEN = ("fork", "notched", "taper")


@dataclass(frozen=True)
class View:
    rgb: np.ndarray
    depth: np.ndarray
    focal: float = F


@dataclass(frozen=True)
class Truth:
    grip: np.ndarray
    target: bool
    axis: tuple[float, float, float]
    center: tuple[float, float, float]

    width_m: float = 0.032

    def hit(self, point):
        if point is None or not self.target:
            return False
        x, y = point
        return bool(0 <= x < N and 0 <= y < N and self.grip[y, x])


def box(w, low, high):
    return [(-w, low), (w, low), (w, high), (-w, high)]


def heads(label, seed):
    r = np.random.default_rng(seed + 17390)
    if label == "pick":
        # Deliberately asymmetric head, with modest changes in length and taper.
        end = r.uniform(0.089, 0.111)
        y = r.uniform(0.069, 0.103)
        return [
            (
                [
                    (-0.072, 0.110),
                    (0.027, 0.110),
                    (end, y),
                    (0.047, 0.145),
                    (-0.072, 0.158),
                ],
                0.037,
            )
        ]
    if label in ("rod", "empty"):
        return []
    if label == "mallet":
        return [(box(0.064, 0.097, 0.16), 0.052)]
    if label == "spade":
        return [
            (
                [
                    (-0.038, 0.084),
                    (0.038, 0.084),
                    (0.041, 0.143),
                    (0.0, 0.194),
                    (-0.041, 0.143),
                ],
                0.021,
            )
        ]
    if label == "bar":
        return [(box(0.097, 0.12, 0.154), 0.035)]
    if label == "block":
        w = r.uniform(0.040, 0.115)
        d = r.uniform(0.010, 0.035)
        a = r.uniform(-0.016, 0.016)
        return [
            (
                [
                    (a - w, 0.13 - d),
                    (a + w, 0.13 - 0.75 * d),
                    (a + w, 0.13 + 0.75 * d),
                    (a - w, 0.13 + d),
                ],
                r.uniform(0.021, 0.049),
            )
        ]
    if label == "fork":
        return [(box(0.079, 0.103, 0.131), 0.032)] + [
            (
                [
                    (x - 0.008, 0.13),
                    (x + 0.008, 0.13),
                    (x + 0.005, 0.185),
                    (x - 0.005, 0.185),
                ],
                0.030,
            )
            for x in (-0.067, 0.0, 0.067)
        ]
    if label == "notched":
        return [
            (
                [
                    (-0.088, 0.121),
                    (-0.07, 0.1),
                    (0.07, 0.1),
                    (0.088, 0.121),
                    (0.088, 0.143),
                    (0.07, 0.158),
                    (-0.07, 0.158),
                    (-0.088, 0.143),
                ],
                0.037,
            )
        ]
    if label == "taper":
        # Difficult lookalike with a straight, centered wedge.
        return [
            (
                [
                    (-0.077, 0.106),
                    (0.037, 0.106),
                    (0.102, 0.131),
                    (0.037, 0.155),
                    (-0.077, 0.155),
                ],
                0.037,
            )
        ]
    if label == "offset_mallet":
        return [(box(0.076, 0.104, 0.155) + np.array([0.022, 0.0]), 0.042)]
    if label == "hoe":
        return [
            ([(-0.054, 0.120), (0.066, 0.123), (0.092, 0.192), (-0.090, 0.184)], 0.034)
        ]
    if label == "crossbar":
        return [
            (
                [
                    (-0.092, 0.11),
                    (0.065, 0.115),
                    (0.065, 0.087),
                    (0.099, 0.087),
                    (0.099, 0.174),
                    (0.065, 0.174),
                    (0.065, 0.15),
                    (-0.092, 0.147),
                ],
                0.038,
            )
        ]
    raise ValueError(label)


@dataclass(frozen=True)
class Rig:
    """Table calibration for the renderer. Contains no object pose."""

    rotation: np.ndarray
    depth_at_origin: float
    offset_xy: tuple[float, float] = (0.0, 0.0)

    @property
    def translation(self):
        return np.array((*self.offset_xy, self.depth_at_origin))

    def table_point(self, xyz):
        return (np.asarray(xyz) - self.translation) @ self.rotation

    def table_direction(self, axis):
        return np.asarray(axis) @ self.rotation


@dataclass(frozen=True)
class Look:
    """One alternative calibrated view, specified without object information."""

    distance_m: float
    tilt_rad: float
    azimuth_rad: float

    def __post_init__(self):
        if not (
            0.50 <= self.distance_m <= 0.92
            and 0 <= self.tilt_rad <= 0.75
            and abs(self.azimuth_rad) <= math.pi
        ):
            raise ValueError("outside observation fixture")


def _layout(seed, style, index=0, look=None):
    if style not in DISTORTIONS:
        raise ValueError(style)
    r = np.random.default_rng(seed)
    yaw = float(r.uniform(-math.pi, math.pi))
    z0 = float(r.uniform(0.61, 0.88))
    tilt = float(r.uniform(0.84, 1.04) if style == "steep" else r.uniform(0.06, 0.77))
    x0, y0 = r.uniform(-0.050, 0.050, 2)
    if type(index) is not int or not 0 <= index <= 2:
        raise ValueError("unknown camera")
    if look is not None:
        if not isinstance(look, Look) or index:
            raise ValueError("ambiguous viewpoint")
        z0, tilt = look.distance_m, look.tilt_rad
    if index:
        # Additional calibrated viewpoints keep the object and clutter fixed.
        z0, tilt = ((0.72, 0.19), (0.765, 0.32))[index - 1]
    c, s = math.cos(tilt), math.sin(tilt)
    a, b = math.cos(yaw), math.sin(yaw)
    world_camera = np.array([[1.0, 0.0, 0.0], [0.0, -c, -s], [0.0, s, -c]])
    if index or look is not None:
        alpha = look.azimuth_rad if look is not None else (1.03, -1.14)[index - 1]
        ca, sa = math.cos(alpha), math.sin(alpha)
        world_camera = world_camera @ np.array(
            [[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]]
        )
    return Rig(world_camera, z0), r, a, b, c, s, x0, y0


def calibration(seed, style, index=0, *, look=None):
    return _layout(seed, style, index, look)[0]


def make(
    seed: int,
    label: str,
    style: str,
    index: int = 0,
    *,
    cover=False,
    look: Look | None = None,
    sample: int = 0,
) -> tuple[View, Truth]:
    views, truth = sequence(
        seed, label, style, index, cover=cover, look=look, sample=sample, count=1
    )
    return views[0], truth


def inside_face(px, py, face):
    """Continuous projected polygon test at pixel centers, including concavities."""
    hit = np.zeros(px.shape, dtype=bool)
    u, v = face[-1]
    for x, y in face:
        if y != v:
            hit ^= ((y > py) != (v > py)) & (px < (u - x) * (py - y) / (v - y) + x)
        u, v = x, y
    return hit


def sequence(
    seed: int,
    label: str,
    style: str,
    index: int = 0,
    *,
    cover=False,
    look: Look | None = None,
    sample: int = 0,
    count: int = 5,
    barriers=None,
    precise=None,
):
    """Reuse one fixed scene across consecutive sensor-noise realizations."""
    if type(count) is not int or not 1 <= count <= 9:
        raise ValueError("capture count")
    if type(sample) is not int or not 0 <= sample <= 32:
        raise ValueError("capture index")
    if precise is None:
        precise = barriers is not None
    rig, r, a, b, c, s, x0, y0 = _layout(seed, style, index, look)
    world_camera, z0 = rig.rotation, rig.depth_at_origin
    rng = np.random.default_rng(seed + 73191)
    rot = np.array([[a, -b, 0.0], [b, a, 0.0], [0.0, 0.0, 1.0]])
    base = rng.uniform(75.0, 190.0, 3)
    grip_color = rng.uniform(30.0, 222.0, 3)
    steel = np.full(3, rng.uniform(75.0, 184.0)) + rng.uniform(-6, 6, 3)
    yy, xx = np.indices((N, N), dtype=float)
    u = (xx - CX) / F
    v = (yy - CX) / F
    # The world plane maps to n.p = h, where n points away from the camera.
    depth = c * z0 / (s * v + c)
    texture = cv.resize(
        rng.normal(0, 14, (18, 18)).astype(np.float32),
        (N, N),
        interpolation=cv.INTER_CUBIC,
    )
    image = np.clip(base + texture[:, :, None], 0, 255).astype(np.uint8)
    mask = np.zeros((N, N), np.uint8)

    def draw(poly, height, color, part, tool=True):
        xy = np.asarray(poly)
        if tool:
            xy = xy @ rot[:2, :2].T + [x0, y0]

        def camera(h):
            return np.column_stack([xy, np.full(len(xy), h)]) @ world_camera.T + [
                0.0,
                0.0,
                z0,
            ]

        bottom = camera(0.0)
        top = camera(height)
        for j in range(-1, len(xy)):
            if j < 0:
                p = top
                shade = 1.0
            else:
                k = (j + 1) % len(xy)
                p = np.stack([bottom[j], bottom[k], top[k], top[j]])
                shade = 0.64 + 0.1 * (j % 2)
            normal = np.cross(p[1] - p[0], p[2] - p[0])
            distance = normal @ p[0]
            face = CX + F * p[:, :2] / p[:, 2:]
            pixel = np.rint(face).astype(np.int32)
            x, y, w, h = cv.boundingRect(pixel)
            xs, ys = max(x, 0), max(y, 0)
            xe, ye = min(x + w, N), min(y + h, N)
            if xe <= xs or ye <= ys:
                continue
            region = np.s_[ys:ye, xs:xe]
            if precise:
                # Rounding the outline before intersecting the ray with a
                # nearly edge-on face can create returns above the solid.
                inside = inside_face(xx[region], yy[region], face)
            else:
                inside = np.zeros((ye - ys, xe - xs), np.uint8)
                cv.fillPoly(inside, [(pixel - [xs, ys]).astype(np.int32)], 1)
            denom = normal[0] * u[region] + normal[1] * v[region] + normal[2]
            z = np.divide(
                distance,
                denom,
                out=np.full_like(denom, np.inf),
                where=np.abs(denom) > 1e-10,
            )
            ok = (
                (inside != 0)
                & (z >= p[:, 2].min() - 0.004)
                & (z <= p[:, 2].max() + 0.004)
                & (z < depth[region])
            )
            depth[region][ok] = z[ok]
            mask[region][ok] = part
            image[region][ok] = np.clip(np.asarray(color) * shade, 0, 255).astype(
                np.uint8
            )

    # Clutter is sampled independently of the label and visibility.
    for _ in range((3 if style == "clear" else 10) if barriers is None else 0):
        cx, cy = rng.uniform(-0.31, 0.31, 2)
        radius = rng.uniform(0.008, 0.033)
        angles = np.arange(6) * (math.pi / 3)
        polygon = np.column_stack(
            [cx + radius * np.cos(angles), cy + radius * np.sin(angles)]
        )
        draw(
            polygon, rng.uniform(0.004, 0.035), base * rng.uniform(0.35, 1.25), 0, False
        )
    width = r.uniform(0.013, 0.017)
    if label != "empty":
        draw(box(0.009, -0.04, 0.137), 0.023, steel, 1)
        draw(box(width, -0.162, 0.028), 0.032, grip_color, 2)
        draw(box(width * 1.07, -0.175, -0.157), 0.034, 0.7 * grip_color, 1)
        for head, height in heads(label, seed):
            draw(head, height, steel, 1)
    if barriers is not None:
        if cover:
            raise ValueError("separate solid and image-only obstruction studies")
        for along, side, length, breadth, height in barriers:
            # Tool Y points along the shaft, local X points to the right.
            y = along - 0.069
            low, high = side - breadth / 2, side + breadth / 2
            ends = (y - length / 2, y + length / 2)
            poly = ((low, ends[0]), (high, ends[0]), (high, ends[1]), (low, ends[1]))
            draw(poly, height, base * rng.uniform(0.35, 1.25), 0)
    if barriers is None and style != "clear" and rng.random() < 0.24:
        along = rng.uniform(-0.125, 0.14)
        draw(box(0.028, along - 0.011, along + 0.011), 0.066, base * 0.76, 0)
    if cover:
        # Extra simulated obstructions are opt-in, independent of the original
        # rendering stream. Some are almost flush with the nominal grip.
        alt = np.random.default_rng(seed + 90911021)
        where = alt.uniform(-0.115, -0.022)
        length = alt.uniform(0.004, 0.021)
        color = alt.uniform(35.0, 210.0, 3)
        elev = alt.uniform(0.033, 0.061)
        draw(box(0.032, where - length, where + length), elev, color, 0)
    # Define a central, visible *upper* grip strip. Side walls do not qualify.
    world = np.stack((u * depth, v * depth, depth - z0), axis=-1) @ world_camera
    tool = (world - [x0, y0, 0.0]) @ rot
    strip = (
        (mask == 2)
        & (tool[:, :, 1] > -0.132)
        & (tool[:, :, 1] < -0.005)
        & (np.abs(tool[:, :, 0]) < width * 0.79)
        & (tool[:, :, 2] > 0.030)
    )
    center = (
        np.array([0.0, -0.069, 0.032]) @ rot.T + [x0, y0, 0.0]
    ) @ world_camera.T + [0.0, 0.0, z0]
    if style == "dim":
        image = (image * 0.33 + 6).astype(np.uint8)
    elif style == "glare":
        tx, ty = rng.uniform(32, 128, 2)
        glare = np.exp(-((xx - tx) ** 2 + (yy - ty) ** 2) / 1200)
        image = np.clip(
            image * (1 - 0.55 * glare[:, :, None]) + 137 * glare[:, :, None], 0, 255
        ).astype(np.uint8)
    rgb = cv.GaussianBlur(image, (3, 3), 0.68)
    views = tuple(
        _readout(rgb, depth, style, seed, index, sample + j) for j in range(count)
    )
    return views, Truth(
        strip,
        label == "pick",
        tuple(map(float, world_camera @ [-b, a, 0.0])),
        tuple(map(float, center)),
        float(2 * width),
    )


def _readout(rgb, depth, style, seed, index, sample):
    noise = np.random.default_rng(seed + 107766 + 8000011 * index + 44000201 * sample)
    rgb = np.clip(rgb.astype(float) + noise.normal(0, 3.4, (N, N, 1)), 0, 255).astype(
        np.uint8
    )
    # Noise on disparity, spatial dropout, and a small frame-wide bias.
    sigma = 0.50 if style == "holes" else 0.23
    disparity = F * 0.12 / depth + noise.normal(0.0, sigma, (N, N))
    measured = F * 0.12 / np.maximum(disparity, 1.0) + float(noise.normal(0, 0.0012))
    missing = noise.random((N, N)) < (0.28 if style == "holes" else 0.045)
    if style == "holes":
        missing |= cv.resize(noise.random((18, 18)), (N, N)) < 0.15
    measured[missing] = np.nan
    return View(rgb, measured.astype(np.float32))
