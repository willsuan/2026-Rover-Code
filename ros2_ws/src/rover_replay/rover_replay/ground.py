"""Forward terrain evidence from registered axial depth, for disconnected replay.

The camera only constrains other witnesses. Nothing here produces rear or
turn coverage, a coverage lease, or a command.
"""

from __future__ import annotations
from dataclasses import dataclass
from enum import IntEnum
import math

import numpy as np
from perception.post_observation import Camera

from .camera import RGBD
from .clock import Stamp
from .geometry import Footprint, Pose
from .guard import Coverage
from .records import Profile, finite, identifier, natural


class Cell(IntEnum):
    UNKNOWN = 0
    SUPPORT = 1
    RISE = 2
    DROP = 3


RES = 0.1
ROWS = 40
COLS = 37
MID = COLS // 2


@dataclass(frozen=True, slots=True)
class Mount:
    camera: Camera = Camera(384, 240, 218.0, 218.0, 191.5, 119.5)
    pose: Pose = Pose(0.08, 0.0, 0.0)
    height_m: float = 0.76
    down_rad: float = math.pi / 6
    roll_rad: float = 0.0
    calibration: str = "ground-rig-v1"

    def __post_init__(self):
        identifier(self.calibration)
        if (
            not isinstance(self.camera, Camera)
            or not isinstance(self.pose, Pose)
            or not finite(self.height_m, self.down_rad, self.roll_rad)
            or not (
                160 <= self.camera.width <= 2048
                and 96 <= self.camera.height <= 1536
                and 0.25 <= self.height_m <= 1.8
                and -0.1 <= self.down_rad <= 1.2
                and abs(self.pose.yaw) <= 0.55
                and abs(self.roll_rad) <= 0.35
                and abs(self.pose.x) <= 0.9
                and abs(self.pose.y) <= 0.6
            )
        ):
            raise ValueError("ground_mount")

    def rotation(self):
        # Optical (+right, +down, +depth) to body (+forward, +left, +up).
        def cs(x):
            return math.cos(x), math.sin(x)

        cy, sy = cs(self.pose.yaw)
        cp, sp = cs(self.down_rad)
        cr, sr = cs(self.roll_rad)
        yaw = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        pitch = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        roll = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        return yaw @ pitch @ roll @ np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])


@dataclass(frozen=True, slots=True)
class Patch:
    stamp: Stamp
    seq: int
    calibration: str
    plane: tuple[float, float, float] | None
    cells: bytes
    points: int
    reason: str

    @property
    def grid(self):
        return np.frombuffer(self.cells, np.uint8).reshape(ROWS, COLS)

    def forward(self, body: Footprint):
        """Uninterrupted support, starting at the leading edge, in metres."""
        if self.reason or self.plane is None:
            return 0.0
        near = math.floor(body.front / RES + 1e-8)
        radius = math.ceil((body.half_width + 0.13 + RES) / RES - 0.5)
        if not 0 <= near < ROWS or not 0 < radius <= MID:
            return 0.0
        corridor = self.grid[near:, MID - radius : MID + radius + 1]
        hazard = np.flatnonzero(np.any(corridor != Cell.SUPPORT, axis=1))
        end = near + int(hazard[0]) if hazard.size else ROWS
        # A cell straddling a drop can contain many supported pixels on the
        # near side. Do not credit its full width up to the next boundary.
        return max(0.0, end * RES - body.front - RES - 0.035)

    def tighten(
        self, other: Coverage, now: int, epoch: int, profile: Profile, body=Footprint()
    ):
        """Return a narrower intersection. Both sources must still be fresh."""
        if not isinstance(other, Coverage):
            raise ValueError("coverage_required")
        stamps = (self.stamp, other.stamp)
        if any(
            s.age(now, epoch) >= profile.coverage_ms
            or s.error_ms > profile.sync_error_ms
            for s in stamps
        ):
            raise ValueError("coverage_age")
        if self.reason or self.plane is None:
            raise ValueError(self.reason or "no_ground_reference")
        # The combined age upper bound is at least as large as either input.
        stamp = Stamp(epoch, min(s.ms for s in stamps), max(s.error_ms for s in stamps))
        if stamp.age(now, epoch) >= profile.coverage_ms:
            raise ValueError("coverage_age")
        gap = self.forward(body)
        # Observed positive or negative steps also veto a nearby sweep. The
        # separate full scan still owns unobserved directions.
        i, j = np.nonzero(self.grid >= Cell.RISE)
        sweep = other.sweep_m
        if len(i):
            distance = float(np.min(np.hypot(i + 0.5, j - MID))) * RES
            sweep = min(
                sweep, max(0.0, distance - body.radius - RES * math.sqrt(2.0) - 0.035)
            )
        return Coverage(
            stamp,
            min(other.forward_m, gap),
            other.rear_m,
            sweep,
            other.speed_mps,
            other.turn_radps,
        )


def _plane(x, y, z, index):
    # One near-plane mean per cell prevents dense nearby pixels from
    # dominating. The body ground reference anchors the intercept.
    ok = (
        (x >= 0.4)
        & (x <= 2.75)
        & (np.abs(y) <= 1.25)
        & (np.abs(z) < 0.05 + 0.15 * x + 0.10 * np.abs(y))
    )
    slot = index[ok]
    count = np.bincount(slot, minlength=ROWS * COLS)
    support = count >= 5

    def reduce(q):
        return (
            np.bincount(slot, weights=q[ok], minlength=len(count))[support]
            / count[support]
        )

    a, b, c = map(reduce, (x, y, z))
    if len(a) < 60 or min(np.sum((a < 1.2) & (sign * b > 0.2)) for sign in (-1, 1)) < 8:
        return None
    design = np.column_stack((a, b, np.ones(len(a))))
    estimate = np.zeros(3, float)
    for scale in (0.15, 0.085, 0.055, 0.035, 0.025):
        residual = c - design @ estimate
        weight = 1.0 / (1.0 + np.square(residual / scale))
        left = design.T * weight
        system = left @ design + np.diag([1e-5, 1e-5, 25.0])
        estimate = np.linalg.solve(system, left @ c)
    diff = np.abs(c - design @ estimate)
    if (
        abs(estimate[2]) > 0.035
        or np.hypot(*estimate[:2]) > math.tan(math.radians(10.0))
        or np.count_nonzero(diff <= 0.035) < max(55, len(c) * 0.58)
        or np.count_nonzero((diff <= 0.035) & (a < 1.2)) < 24
    ):
        return None
    return tuple(map(float, estimate))


class GroundView:
    """A bounded, stateless patch per capture. No persistence through a blind frame."""

    def __init__(self, mount: Mount, epoch: int, profile: Profile, *, adaptive=True):
        if type(adaptive) is not bool:
            raise ValueError("ground_policy")
        self.mount = mount
        self.epoch = natural(epoch, 1)
        self.profile = profile
        self.adaptive = adaptive
        self.last_seq = 0
        self.last_image = -1
        self.last_depth = -1
        self.last_ready = -1
        self.blocked = False
        camera = mount.camera
        self.step = max(1, round(max(camera.width / 384, camera.height / 240)))
        v, u = np.mgrid[0 : camera.height : self.step, 0 : camera.width : self.step]
        a = ((u - camera.cx) / camera.fx).astype(np.float32)
        b = ((v - camera.cy) / camera.fy).astype(np.float32)
        self.rays = tuple(
            (r * a + s * b + t).astype(np.float32) for r, s, t in mount.rotation()
        )

    def consume(self, now: int, frame: RGBD):
        natural(now)
        natural(frame.seq, 1)
        s, t = frame.stamp, frame.depth_stamp
        if (
            s.epoch != self.epoch
            or t.epoch != self.epoch
            or now < self.last_ready
            or s.ms < self.last_image
            or t.ms < self.last_depth
        ):
            self.blocked = True
        if self.blocked:
            raise ValueError("ground_reset")
        self.last_ready = now
        if (
            frame.seq <= self.last_seq
            or s.ms == self.last_image
            or t.ms == self.last_depth
        ):
            raise ValueError("ground_repeat")
        self.last_seq = frame.seq
        self.last_image, self.last_depth = s.ms, t.ms
        stamp = Stamp(self.epoch, min(s.ms, t.ms), max(s.error_ms, t.error_ms))
        if (
            max(s.ms, t.ms) > now
            or stamp.age(now, self.epoch) >= self.profile.coverage_ms
            or stamp.error_ms > self.profile.sync_error_ms
            or abs(s.ms - t.ms) + s.error_ms + t.error_ms > 10
        ):
            raise ValueError("ground_timing")
        c = self.mount.camera
        if frame.calibration != self.mount.calibration or frame.camera != c:
            raise ValueError("ground_calibration")
        z = frame.depth
        if (
            not isinstance(z, np.ndarray)
            or z.dtype not in (np.float32, np.float64)
            or z.shape != (c.height, c.width)
        ):
            raise ValueError("ground_depth")
        return self._patch(stamp, frame.seq, z[:: self.step, :: self.step])

    def _patch(self, stamp, seq, depth):
        valid = np.isfinite(depth) & (depth > 0.15) & (depth < 6.0)
        d = np.where(valid, depth, 0.0).astype(np.float32)
        u, v, w = self.rays
        x = self.mount.pose.x + u * d
        y = self.mount.pose.y + v * d
        z = self.mount.height_m + w * d
        row = np.floor(x / RES).astype(np.int32)
        col = np.floor(y / RES + 0.5).astype(np.int32) + MID
        keep = valid & (row >= 0) & (row < ROWS) & (col >= 0) & (col < COLS)
        index = row[keep] * COLS + col[keep]
        x, y, z = x[keep], y[keep], z[keep]
        plane = _plane(x, y, z, index) if self.adaptive else (0.0, 0.0, 0.0)
        cells = np.zeros(ROWS * COLS, np.uint8)
        if plane is not None:
            a, b, c = plane
            error = z - (a * x + b * y + c)

            def count(mask):
                return np.bincount(index[mask], minlength=cells.size)

            flat = count(np.abs(error) <= 0.04)
            high = count(error >= 0.07)
            low = count(error <= -0.07)
            total = np.bincount(index, minlength=cells.size)
            # Sparse or contradictory returns can deny support. Never fill
            # shadows under a step or infer a floor where no ray returned.
            cells[(flat >= 5) & (flat >= 0.80 * total) & (high + low < 3)] = (
                Cell.SUPPORT
            )
            cells[high >= 3] = Cell.RISE
            cells[low >= 3] = Cell.DROP
        return Patch(
            stamp,
            seq,
            self.mount.calibration,
            plane,
            cells.tobytes(),
            int(len(index)),
            "" if plane is not None else "no_ground_reference",
        )
