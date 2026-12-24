"""Read only known numeric buffers from the six public DRIVE tables.

The original files use a pandas pickle layout. Never reconstruct Python objects.
Validate the exact published bytes before examining literal labels and arrays.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickletools

import numpy as np
from rover_replay.records import digest

DT = 0.05
STEPS = 40
ROWS = 3
SHOTS = (0, 4, 12, 24)
SPLITS = ("fit", "dev", "same", "support", "shift")


@dataclass(frozen=True)
class Robot:
    radius: float
    width: float
    speed: float
    turn: float
    side: float


# Modelling constants from the published slip parser, in metres and seconds.
# A 4 rad/s cap is inactive on the bounded HD2 differential drive.
ROBOTS = {
    "husky": Robot(0.165, 0.55, 1.0, 1.0, 7.0),
    "hd2": Robot(0.116, 0.5927, 1.2, 4.0, 10.0),
    "warthog": Robot(0.30, 1.1652, 5.0, 4.0, 14.0),
}


@dataclass(frozen=True)
class Log:
    name: str
    groups: int
    size: int
    sha: str


FILES = {
    "husky": (
        Log(
            "husky_tile",
            133,
            4709859,
            "37e261b60ed18ed46840694d7737c02dd1adb31f2bdad502ab3f5aba8373dd4f",
        ),
        Log(
            "husky_snow",
            201,
            7089387,
            "433c147d3c6e4350d0f7658f2cd330c1489b4030ace0cc6398f0bc07cc24148b",
        ),
    ),
    "hd2": (
        Log(
            "hd2_tile",
            211,
            7439325,
            "5ec4479a8bd427b886a039eaff32054494a5b67face30925cebe3609f844f539",
        ),
        Log(
            "hd2_snow",
            206,
            7264347,
            "1bb0ac2903fac28268682a627b3a613e33bd769246bdbe961ff2c49add785f8d",
        ),
    ),
    "warthog": (
        Log(
            "warthog_gravel",
            120,
            4254954,
            "be96de3c753b572075b91cafcd6ec117fa408171b9ee80fdc576dccc9a6b4060",
        ),
        Log(
            "warthog_ice",
            197,
            6949419,
            "049209add3ff04fb0e6d441d2fe6cc7a8146c3f411f69eef157d798b25e024d9",
        ),
    ),
}
LABELS = "176241aba84ec9f7b37256d5e17442f2e4c6d07e5113c5381f173ed50554ed10"
PLACEMENT = "ab09f24768257eef36846d6f52396d31d966ea472251191a4c019ffdd8613643"


def check_array(a, shape):
    if (
        type(a) is not np.ndarray
        or a.shape != shape
        or a.dtype not in (np.float32, np.float64)
        or not np.isfinite(a).all()
    ):
        raise ValueError("array dimensions or numeric values")


@dataclass(frozen=True)
class Request:
    """No identifiers, masks, surface labels, future measurements or fitted data."""

    vehicle: str
    wheels: np.ndarray  # one measured start only
    turn: np.ndarray  # initial IMU reading
    plan: np.ndarray  # future *requests*

    def __post_init__(self):
        if (
            self.vehicle not in ROBOTS
            or not isinstance(self.plan, np.ndarray)
            or self.plan.ndim != 3
        ):
            raise ValueError("vehicle or plan")
        n = len(self.plan)
        if not 1 <= n <= 8192 or not 1 <= self.plan.shape[1] <= STEPS:
            raise ValueError("empty or oversized query")
        check_array(self.wheels, (n, 2))
        check_array(self.turn, (n,))
        check_array(self.plan, (n, self.plan.shape[1], 2))
        if (
            np.abs(self.plan).max() > 40
            or np.abs(self.wheels).max() > 80
            or np.abs(self.turn).max() > 20
        ):
            raise ValueError("speed outside diagnostic range")

    @property
    def robot(self):
        return ROBOTS[self.vehicle]

    def prefix(self, n):
        if not 1 <= n <= self.plan.shape[1]:
            raise ValueError("invalid prefix")
        return Request(self.vehicle, self.wheels, self.turn, self.plan[:, :n])

    def take(self, rows):
        return Request(
            self.vehicle, self.wheels[rows], self.turn[rows], self.plan[rows]
        )

    def reflect(self):
        return Request(
            self.vehicle, self.wheels[:, ::-1], -self.turn, self.plan[:, :, ::-1]
        )

    def blind(self):
        return Request(
            self.vehicle,
            np.zeros_like(self.wheels),
            np.zeros_like(self.turn),
            self.plan,
        )


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


@dataclass(frozen=True)
class Panel:
    source: str
    split: str
    groups: np.ndarray
    request: Request
    target: np.ndarray
    early: int

    def __post_init__(self):
        n = len(self.groups)
        if (
            not n
            or self.split not in SPLITS
            or self.groups.shape != (n,)
            or self.groups.dtype.kind not in "iu"
            or not np.all(np.diff(self.groups) == 1)
            or len(self.request.plan) != ROWS * n
            or self.request.plan.shape[1] != STEPS
        ):
            raise ValueError("incomplete command group")
        check_array(self.target, (ROWS * n, STEPS, 3))

    def cut(self, n):
        if self.split != "support" or n not in SHOTS[1:] or n > len(self.groups):
            raise ValueError("unsupported calibration count")
        sl = slice(0, n * ROWS)
        return Panel(
            self.source,
            self.split,
            self.groups[:n],
            self.request.take(sl),
            self.target[sl],
            -1,
        )


def schedule(vehicle, split):
    source, shifted = FILES[vehicle]
    a, b = 7 * source.groups // 10, 85 * source.groups // 100
    spec = {
        "fit": (source, 0, a),
        "dev": (source, a + 2, b),
        "same": (source, b + 2, source.groups),
        "support": (shifted, 0, SHOTS[-1]),
        "shift": (shifted, SHOTS[-1] + 2, shifted.groups),
    }
    log, start, stop = spec[split]
    return log, np.arange(start, stop)


def columns(root, log):
    if log not in (item for pair in FILES.values() for item in pair):
        raise ValueError("unknown data source")
    path = Path(root) / (log.name + "_dataframe.pkl")
    if not path.is_file() or path.is_symlink() or path.stat().st_size != log.size:
        raise ValueError("missing file or size mismatch for " + log.name)
    contents = path.read_bytes()
    if digest(contents) != log.sha:
        raise ValueError("changed DRIVE file " + log.name)
    # The first pandas block stores the 1,138 floating columns we address.
    # Its placement array gives the corresponding indices in the label list.
    # The remaining blocks contain derived fields we never need to read.
    strings = []
    blocks = []
    for opcode, value, _ in pickletools.genops(contents):
        if opcode.name == "SHORT_BINUNICODE":
            strings.append(value)
        elif opcode.name == "BYTEARRAY8" and len(blocks) < 2:
            blocks.append(bytes(value))
    names = strings[26 : 26 + 1458]
    if (
        len(blocks) != 2
        or len(blocks[0]) != 1138 * log.groups * ROWS * 8
        or digest(blocks[1]) != PLACEMENT
        or digest("|".join(names).encode()) != LABELS
    ):
        raise ValueError("unexpected table layout")
    values = np.frombuffer(blocks[0], "<f8").reshape(1138, log.groups * ROWS)
    index = np.frombuffer(blocks[1], "<i8")
    return {names[k]: v for k, v in zip(index, values, strict=True)}


def groups(z):
    step = z["calib_step"].reshape(-1, ROWS)
    index = np.arange(len(step))
    trans = z["transitory_state_mask"].reshape(-1, ROWS)
    steady = z["steady_state_mask"].reshape(-1, ROWS)
    if not (
        np.all(step[:, 1:] == index[:, None])
        and np.all((step[:, 0] == index) | (step[:, 0] == index - 1))
        and np.all(trans == [1, 0, 0])
        and np.all(steady == [0, 1, 1])
    ):
        raise ValueError("incomplete transition or shifted interval")
    return step[:, 0] != index


def load(root, vehicle, split):
    log, ix = schedule(vehicle, split)
    z = columns(root, log)
    early = groups(z)
    rows = (ix[:, None] * ROWS + np.arange(ROWS)).reshape(-1)

    def seq(name):
        return np.stack([z[f"{name}_{i}"][rows] for i in range(STEPS)], axis=1)

    def initial(name):
        return z[name + "_0"][rows]

    request = Request(
        vehicle,
        np.column_stack([initial(side + "_wheel_vel") for side in ("left", "right")]),
        initial("imu_yaw"),
        np.stack([seq("cmd_left"), seq("cmd_right")], axis=2),
    )
    pose = np.stack([seq("icp_" + name) for name in ("x", "y", "yaw")], axis=2)
    end = np.stack([z["gt_icp_" + name][rows] for name in ("x", "y", "yaw")], axis=1)
    if np.max(abs(pose[:, 0])) > 1.0e-7:
        raise ValueError("nonlocal reference")
    target = np.concatenate([pose[:, 1:], end[:, None]], axis=1)
    target[:, :, 2] = wrap(target[:, :, 2])
    return Panel(log.name, split, ix, request, target, int(early[ix].sum()))
