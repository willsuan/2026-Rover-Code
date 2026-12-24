"""Time-ordered 5 Hz stereo constraints. No simulator, labels or encoders."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from rover_replay import local_motion as L
from rover_replay.records import natural
from visual_motion import imu
from visual_motion.reacquire import accelerated, features, metric, observer, wide

BLOCK = 5
STRIDE = 2
LONG = 10
MAXIMUM = 12
MODES = ("short", "sparse", "dense")
WIDTH = features.COUNTS["context"] + 10
BODY = 12


def turn(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@dataclass(frozen=True)
class Observation:
    index: int
    pose: np.ndarray
    orientation: np.ndarray
    pixels: np.ndarray


@dataclass(frozen=True)
class Edges:
    # Each negative start denotes no edge. Indices count 100 ms intervals.
    anchor: np.ndarray
    delta: np.ndarray
    statistics: np.ndarray
    valid: np.ndarray
    strong: np.ndarray


@dataclass(frozen=True)
class Update:
    index: int
    pose: np.ndarray
    body: np.ndarray
    delivered: bool
    edges: Edges


def query(before, now):
    """Express both camera orientations and displacement at the earlier heading."""
    pose = before.pose
    q = turn(-pose[2])
    return metric.Exposure(
        np.stack([before.pixels, now.pixels]),
        np.stack([q @ before.orientation, q @ now.orientation]),
        q[:2, :2] @ (now.pose[:2] - pose[:2]),
        now.index - before.index,
    )


def measure(e):
    local, outer = accelerated.joint(e)
    credible = features.accepted(local)
    p = local.both
    # An accepted inner peak is decisive for the veto. Avoid recentering it.
    checked = wide.Check(None, "local_support") if credible else wide.confirm(e, outer)
    extended = checked.delta is not None
    valid = extended or features.present(local)
    delta = checked.delta if extended else p.shift if valid else np.zeros(2)
    stats = np.r_[
        features.vector(e, local),
        outer.delta,
        outer.score,
        outer.margin,
        outer.disagreement,
        float(outer.edge),
        delta,
        float(extended),
        float(credible),
    ]
    if stats.shape != (WIDTH,) or not np.isfinite(stats).all():
        raise ValueError("invalid camera relation")
    return delta, stats, valid, credible or extended


class Frontend:
    """One frame at launch, 100 ms gyro updates, optional stereo every other step."""

    def __init__(self, up, first, *, mode="dense"):
        if mode not in MODES:
            raise ValueError("unknown keyframe schedule")
        self._attitude = imu.Attitude(up)
        self._orientation = imu.level(up)
        self._reader = L.Reader("none")
        self._mode = mode
        self._index = 0
        self._failed = False
        self._frames = {}
        pixels = observer.snapshot(first)
        if pixels is not None:
            self._frames[0] = Observation(0, np.zeros(3), self._orientation, pixels)

    def update(self, index, requests, rates, frame):
        if self._failed:
            raise ValueError("aborted sparse tracking")
        self._failed = True
        if (
            natural(index, 1, L.MAX_BLOCKS) != self._index + 1
            or type(requests) is not np.ndarray
            or requests.shape != (BLOCK, 2)
            or requests.dtype.kind != "f"
            or not np.isfinite(requests).all()
            or np.max(abs(requests)) > 1.20001
            or (index % STRIDE and frame is not None)
        ):
            raise ValueError("invalid sparse observation")
        interval = self._attitude.advance(rates)
        self._orientation = self._orientation @ interval.previous_from_current
        u = requests.mean(axis=0).astype("f4")
        omega = float(np.float32(interval.angle / 0.1))
        step = self._reader.feed(tuple(map(float, u)), (), omega)
        x, y, yaw = step.pose.x, step.pose.y, step.pose.yaw
        pose = np.array([x, y, yaw])
        body = np.r_[
            u,
            step.forward,
            step.lateral,
            omega,
            step.spread,
            self._orientation[2],
            rates[-1],
        ]
        if body.shape != (BODY,) or not np.isfinite(body).all():
            raise ValueError("invalid sparse motion measurement")
        z = Edges(
            np.full(2, -1, dtype="i4"),
            np.zeros((2, 2)),
            np.zeros((2, WIDTH)),
            np.zeros(2, bool),
            np.zeros(2, bool),
        )
        self._frames = {i: f for i, f in self._frames.items() if index - i <= MAXIMUM}
        pixels = observer.snapshot(frame)
        if pixels is not None:
            current = Observation(index, pose.copy(), self._orientation, pixels)
            if self._frames:
                previous = max(self._frames)
                origins = [previous]
                include = self._mode == "dense" or (
                    self._mode == "sparse" and index % LONG == 0
                )
                if (
                    include
                    and index - LONG in self._frames
                    and previous != index - LONG
                ):
                    origins.append(index - LONG)
                for k, i in enumerate(origins):
                    before = self._frames[i]
                    e = query(before, current)
                    if np.linalg.norm(e.prior) > 2.6:
                        continue
                    delta, stats, valid, credible = measure(e)
                    z.anchor[k] = i
                    z.statistics[k] = stats
                    z.delta[k] = turn(before.pose[2])[:2, :2] @ delta
                    z.valid[k] = valid
                    z.strong[k] = credible
            self._frames[index] = current
        self._index = index
        self._failed = False
        return Update(index, pose, body, frame is not None, z)


def acquire(up, commands, rates, frames, *, mode="dense"):
    """Inputs are original slots. Odd images are intentionally never inspected."""
    n = len(frames) - 1
    if (
        commands.shape != (n * BLOCK, 2)
        or rates.shape != (n * BLOCK + 1, 3)
        or not 1 <= n <= L.MAX_BLOCKS
    ):
        raise ValueError("incomplete sparse recording")
    front = Frontend(up, frames[0], mode=mode)
    rows = []
    for j in range(n):
        start = j * BLOCK
        frame = frames[j + 1] if not (j + 1) % STRIDE else None
        rows.append(
            front.update(
                j + 1,
                commands[start : start + BLOCK],
                rates[start : start + BLOCK + 1],
                frame,
            )
        )
    return rows


def arrays(rows):
    return {
        k: np.stack([getattr(r, k) for r in rows])
        for k in ("pose", "body", "delivered")
    } | {
        k: np.stack([getattr(r.edges, k) for r in rows])
        for k in ("anchor", "delta", "statistics", "valid", "strong")
    }
