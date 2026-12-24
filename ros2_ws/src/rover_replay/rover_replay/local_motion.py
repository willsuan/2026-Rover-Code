"""Bounded, passive dead reckoning from synthetic rate evidence.

This is a single-drive observer. It has no route, pose, rest detector or
actuation output. A new run needs new history and a new stationary zero.
"""

from __future__ import annotations

from base64 import b64decode
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
import math
from types import MappingProxyType
import numpy as np

from .records import digest, parse, finite
from .geometry import Pose

PROFILE = "9abec48356dbe48036aef77f81c3be9992d767427d469678e4f8c6b29cf12db0"
LOCATIONS = MappingProxyType(
    {
        "none": (),
        "rear": ("RL", "RR"),
        "four": ("FL", "RL", "FR", "RR"),
        "six": ("FL", "ML", "RL", "FR", "MR", "RR"),
    }
)
DILATIONS = (1, 2, 4, 8)
MAX_BLOCKS = 100
RADIUS_M = 0.14
TRACK_M = 0.93
DT = 0.1


def _load(raw):
    if digest(raw) != PROFILE:
        raise ValueError("local_motion_profile")
    manifest = parse(raw)

    def decode(content, shape):
        a = np.frombuffer(b64decode(content, validate=True), dtype="<f4").reshape(shape)
        if not np.isfinite(a).all():
            raise ValueError("invalid_parameter")
        return a

    if (
        manifest["format"] != "local-motion-1"
        or manifest["scope"] != "synthetic"
        or tuple(manifest["dilations"]) != DILATIONS
        or manifest["nominal_m"] != [RADIUS_M, TRACK_M]
        or [manifest["tick_ms"], manifest["samples"]] != [20, 5]
        or manifest["encoders"]
        != {k: [LOCATIONS["six"].index(ch) for ch in v] for k, v in LOCATIONS.items()}
    ):
        raise ValueError("motion_contract")
    sizes = {"embed": 32, "read": 3}
    for i in range(len(DILATIONS)):
        sizes[f"local.{i}"] = sizes[f"past.{i}"] = 32
    params = {}
    for name, n in sizes.items():
        params[name] = decode(manifest["weights"][name + ".weight"], (n, 32)).T
        if not name.startswith("past"):
            params[name + ".bias"] = decode(manifest["weights"][name + ".bias"], (n,))
    return (decode(manifest["fir"], (15,)), MappingProxyType(params))


@lru_cache(maxsize=1)
def _reader():
    return _load(
        files(__package__).joinpath("profiles", "local-motion-1.json").read_bytes()
    )


def _checked(values, length, bound):
    if (
        type(values) is not tuple
        or len(values) != length
        or not finite(*values)
        or any(abs(x) > bound for x in values)
    ):
        raise ValueError("motion_reading")
    return values


def _unit(x):
    return x / (1.0 + np.exp(-np.clip(x, -35.0, 35.0)))


@dataclass(frozen=True, slots=True)
class Step:
    """Mean horizontal velocity in the block's mid-heading frame."""

    forward: float
    lateral: float
    turn: float
    spread: float | None
    pose: Pose


class Reader:
    """One recurrence per 100 ms block. Never reuse a reader across drives."""

    def __init__(self, layout, method="mixed"):
        if (
            type(layout) is not str
            or layout not in LOCATIONS
            or method not in ("mixed", "average", "median")
        ):
            raise ValueError("unknown_reader")
        self._layout = layout
        self._method = method
        self._count = 0
        self._prior, self._params = _reader()
        self._u = np.zeros((len(self._prior), 2), np.float32)
        self._past = tuple(deque(maxlen=d) for d in DILATIONS)
        self._pose = Pose(0.0, 0.0, 0.0)

    @property
    def layout(self):
        return self._layout

    @property
    def pose(self):
        return self._pose

    def _features(self, u, wheels, omega):
        side = wheels.mean(1)
        v = float(side.mean())
        spin = float(side[1] - side[0]) / TRACK_M
        residual = spin - omega
        end = wheels[:, -1] - wheels[:, 0]
        middle = (
            wheels[:, 1] - 0.5 * (wheels[:, 0] + wheels[:, 2])
            if self.layout == "six"
            else (0.0, 0.0)
        )
        span = np.ptp(wheels, axis=1)
        turn = float(u[1] - u[0])
        total = float((u[0] + u[1]) * 0.5)
        slip = total - v
        # Only the signed yaw/lateral columns and side order change on reflection.
        a = np.empty((2, 32), np.float32)
        a[0, :20] = (
            v,
            spin,
            omega,
            residual,
            slip,
            total,
            turn,
            v * abs(omega),
            v * abs(spin),
            v * omega,
            abs(v) * omega,
            v * abs(residual),
            omega * abs(residual),
            residual * abs(omega),
            v * v,
            v * residual,
            abs(v),
            abs(omega),
            abs(residual),
            abs(slip),
        )
        a[1, :20] = a[0, :20]
        for i in (1, 2, 3, 6, 9, 10, 12, 13, 15):
            a[1, i] = -a[0, i]
        a[0, 20:26] = (*end, *middle, *span)
        a[0, 20:26] *= 7.0
        a[0, 26:28] = side - u
        a[1, 20:28].reshape(4, 2)[:] = a[0, 20:28].reshape(4, 2)[:, ::-1]
        a[:, 28:] = 0.0
        a[:, 28 + tuple(LOCATIONS).index(self.layout)] = 1.0
        np.clip(a, -6.0, 6.0, out=a)
        return v, a

    def _network(self, a):
        w = self._params
        h = _unit(a @ w["embed"] + w["embed.bias"])
        for i, trail in enumerate(self._past):
            z = h @ w[f"local.{i}"] + w[f"local.{i}.bias"]
            if len(trail) == trail.maxlen:
                z += trail[0] @ w[f"past.{i}"]
            trail.append(h)
            h = h + 0.65 * _unit(z)
        left, right = h @ w["read"] + w["read.bias"]
        scale = math.exp(min(0.5, max(-7.0, 0.5 * float(left[2] + right[2]) - 4.0)))
        return 0.1 * float(left[0] + right[0]), 0.1 * float(left[1] - right[1]), scale

    def feed(self, request, rates, omega):
        """Calibrated, synchronized mean rates only. No timestamp checks here."""
        if self._count >= MAX_BLOCKS:
            raise ValueError("end_of_drive")
        _checked(request, 2, 1.20001)
        _checked(rates, len(LOCATIONS[self.layout]), 80)
        _checked((omega,), 1, 20)
        u = np.asarray(request, dtype=np.float32)
        turn = float(np.float32(omega))
        if self.layout == "none":
            self._u[1:] = self._u[:-1]
            self._u[0] = u
            wheels = (self._prior @ self._u).reshape(2, 1)
        else:
            wheels = np.asarray(rates, dtype=np.float32).reshape(2, -1) * RADIUS_M
        lateral = 0.0
        spread = None
        if self._method == "mixed":
            v, a = self._features(u, wheels, turn)
            delta, lateral, spread = self._network(a)
            velocity = v + delta
        elif self._method == "median" and rates:
            velocity = float(
                np.median(wheels + np.array([[1.0], [-1.0]]) * (turn * TRACK_M / 2))
            )
        else:
            velocity = float(wheels.mean())
        p = self._pose
        mid = p.yaw + turn * DT * 0.5
        c, s = math.cos(mid), math.sin(mid)
        self._pose = Pose(
            p.x + (c * velocity - s * lateral) * DT,
            p.y + (s * velocity + c * lateral) * DT,
            p.yaw + turn * DT,
        )
        self._count += 1
        return Step(velocity, lateral, turn, spread, self._pose)
