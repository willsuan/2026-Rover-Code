"""Read pinned numeric tables. Separate the observing window from scoring labels."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from collections import Counter
import re
import numpy as np

from rover_replay.records import digest

HISTORY = 10
STEPS = 20
DT = 0.10
FIELDS = ("speed", "steering", "body_x", "body_y", "turn", "gyro_x", "gyro_y", "gyro_z")
COLUMNS = (
    "timestamp_ns,pos_x,pos_y,pos_z,quat_x,quat_y,quat_z,quat_w,"
    "l_vel_x,l_vel_y,l_vel_z,a_vel_x,a_vel_y,a_vel_z,steering,speed"
)
DEVELOPMENT = ("fit", "dev")
RESERVED = ("grass", "gravel")
FILENAME = re.compile(
    r"(train|nominal_test_set)/(drive_grass_grand_axe|drive_gravel_pit_casault|grass_[123])"
    r"__([1-9][0-9]*)__([a-z_]+_state)"
)
SOURCE = "b709295634da3042bb555bcdfa307724943407b3"
MODES = (
    "running_state",
    "ready_state",
    "geofence_creation_state",
    "back_to_geofence_state",
)
ACTIVE = MODES[0]
NS = 1_000_000_000


def phase(stem):
    m = FILENAME.fullmatch(stem)
    if not m or m[4] not in MODES:
        raise ValueError("unrecognized trajectory")
    if m[2] == "drive_gravel_pit_casault":
        return "gravel"
    if m[1] == "nominal_test_set":
        return "grass"
    return "dev" if m[2] == "grass_3" else "fit"


def catalog(split):
    if split not in (*DEVELOPMENT, *RESERVED):
        raise ValueError("unknown split")
    path = Path(__file__).with_name(
        "development.csv" if split in DEVELOPMENT else "reserved.csv"
    )
    transfer = {}
    seen = set()
    for line in path.read_text(encoding="ascii").splitlines():
        stem, size, key = line.split(",")
        group = phase(stem)
        if (
            group not in (DEVELOPMENT if split in DEVELOPMENT else RESERVED)
            or stem in seen
            or not re.fullmatch(r"[a-f0-9]{64}", key)
            or not 100 < int(size) < 3_000_000
        ):
            raise ValueError("unexpected manifest")
        seen.add(stem)
        if split == group:
            transfer[stem] = (int(size), key)
    if len(transfer) != {"fit": 61, "dev": 14, "grass": 9, "gravel": 28}[split]:
        raise ValueError("unexpected recording count")
    return transfer


def measure(values, shape):
    if (
        type(values) is not np.ndarray
        or values.shape != shape
        or values.dtype not in (np.float32, np.float64)
        or not np.isfinite(values).all()
    ):
        raise ValueError("record shape or non-finite measurement")


def require_time(t, shape):
    if (
        type(t) is not np.ndarray
        or t.dtype != np.int64
        or t.shape != shape
        or np.any(t < 0)
        or np.any(t > 8_000_000_000_000_000_000)
    ):
        raise ValueError("capture clock")


def wrap(x):
    return np.arctan2(np.sin(x), np.cos(x))


def local(delta, angle):
    c = np.cos(angle)
    s = np.sin(angle)
    x, y = delta[..., 0], delta[..., 1]
    return np.stack((c * x + s * y, c * y - s * x), axis=-1)


def relative(pose, initial):
    return np.concatenate(
        (
            local(pose[..., :2] - initial[..., :2], initial[..., 2]),
            wrap(pose[..., 2:3] - initial[..., 2:3]),
        ),
        axis=-1,
    )


def coordinates(values):
    q = values[:, 3:7]
    size = np.linalg.norm(q, axis=1)
    if (abs(size - 1) > 1e-3).any():
        raise ValueError("invalid measured quaternion")
    x, y, z, w = (q / size[:, None]).T
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.column_stack((values[:, :2], yaw))


def blocked(commands):
    pair = np.rint(np.abs(commands) * 10000).astype(np.int64)
    return (2 * pair[..., 1] + pair[..., 0]) % 5 == 0


def timing(stamps):
    dt = np.diff(stamps, axis=-1)
    return ((dt >= 70_000_000) & (dt <= 130_000_000)).all(axis=-1)


@dataclass(frozen=True)
class Drive:
    stamps: np.ndarray
    pose: np.ndarray
    imu: np.ndarray
    controls: np.ndarray

    def __post_init__(self):
        n = len(self.pose)
        require_time(self.stamps, (n,))
        for matrix, m in ((self.pose, 3), (self.imu, 3), (self.controls, 2)):
            measure(matrix, (n, m))
        if n < 1 or np.max(abs(self.controls)) > 10 or np.max(abs(self.imu)) > 50:
            raise ValueError("unexpected signal scale")


def read(raw, size, key):
    if len(raw) != size or digest(raw) != key:
        raise ValueError("recording differs from published input")
    header, sep, data = raw.partition(b"\n")
    if not sep or header != COLUMNS.encode("ascii"):
        raise ValueError("unrecognized column order")
    rows = data.splitlines()
    if not rows or any(line.count(b",") != 15 for line in rows):
        raise ValueError("incomplete row")
    stamps = np.array([int(line.split(b",", 1)[0]) for line in rows], dtype=np.int64)
    values = np.loadtxt(rows, delimiter=",", ndmin=2, dtype=float, usecols=range(1, 16))
    measure(values, (len(stamps), 15))
    return Drive(stamps, coordinates(values), values[:, 10:13], values[:, [14, 13]])


@dataclass(frozen=True)
class Request:
    """Ten finished 100 ms sensor intervals plus proposed forward and angular demands.

    No clocks, positional labels, absolute attitude, file identities or masks.
    History features are in FIELDS order. Prediction accepts any prefix.
    """

    history: np.ndarray
    control: np.ndarray

    def __post_init__(self):
        c = self.control
        if (
            not isinstance(c, np.ndarray)
            or c.ndim != 3
            or not 1 <= len(c) <= 100_000
            or not 1 <= c.shape[1] <= STEPS
        ):
            raise ValueError("command horizon")
        measure(c, (len(c), c.shape[1], 2))
        measure(self.history, (len(c), HISTORY, len(FIELDS)))
        if (abs(c) > 10).any() or (abs(self.history[:, :, :2]) > 10).any():
            raise ValueError("command scale")

    def take(self, ix):
        return Request(self.history[ix], self.control[ix])

    def prefix(self, count):
        if type(count) is not int or not 1 <= count <= self.control.shape[1]:
            raise ValueError("prefix length")
        return Request(self.history, self.control[:, :count])

    def reflect(self):
        return Request(
            self.history * [1, -1, 1, -1, -1, -1, 1, -1], self.control * [1, -1]
        )

    def intervene(self, fault):
        h = self.history.copy()
        u = self.control.copy()
        if fault == "odometry":
            h[:, :, 2:5] = 0
        elif fault == "frozen":
            h[:, :, 7] = h[:, :1, 7]
        elif fault == "delay":
            u = np.concatenate([h[:, -2:, :2], u], axis=1)[:, : u.shape[1]]
        elif fault == "history":
            h[:] = 0
        elif fault == "shift":
            if len(u) < 2:
                raise ValueError("at least two controls required")
            order = np.random.default_rng(93651).permutation(len(u))
            u[order] = u[np.roll(order, 1)]
        else:
            raise ValueError("unrecognized intervention")
        return Request(h, u)


def sensors(stamps, pose, imu, u):
    """Only inputs completed before the first planned interval."""
    n = len(stamps)
    require_time(stamps, (n, HISTORY + 1))
    measure(pose, (n, HISTORY + 1, 3))
    measure(imu, (n, HISTORY, 3))
    measure(u, (n, HISTORY, 2))
    if not timing(stamps).all():
        raise ValueError("irregular observation gap")
    dt = np.diff(stamps, axis=1) / NS
    rate = relative(pose[:, 1:], pose[:, :-1]) / dt[..., None]
    return np.concatenate([u, rate, imu], axis=2)


def admitted(stamps, pose, imu, prior, control, *, valid, mode):
    """Passive boundary for explicitly marked data loss or unsupported controls."""
    if mode != ACTIVE or valid is not True:
        raise ValueError("unavailable motion inputs")
    return Request(sensors(stamps, pose, imu, prior), control)


@dataclass(frozen=True)
class Panel:
    request: Request
    future: np.ndarray
    trajectory: np.ndarray
    route: np.ndarray
    row: np.ndarray
    split: str
    active: bool
    counts: dict

    def __post_init__(self):
        n = len(self.row)
        measure(self.future, (n, STEPS, 6))
        measure(self.trajectory, (n, STEPS, 3))
        if (
            self.request.control.shape != (n, STEPS, 2)
            or self.route.shape != (n,)
            or self.route.dtype.kind not in "iu"
            or self.row.shape != (n,)
            or self.row.dtype.kind not in "iu"
            or self.split not in (*DEVELOPMENT, *RESERVED)
            or type(self.active) is not bool
        ):
            raise ValueError("inconsistent motion panel")

    def __len__(self):
        return len(self.row)

    def masks(self):
        plan = self.request.control
        commands = np.concatenate([self.request.history[:, -1:, :2], plan], axis=1)
        transition = (abs(np.diff(commands, axis=1)) > 0.01).any(axis=(1, 2))
        return dict(
            all=np.ones(len(self), bool),
            reserve=blocked(plan).all(1),
            transition=transition,
            steady=~transition,
        )


def windows(d, stride, hide):
    """Choose by sensor clocks and commands only. No exclusion by speed or error."""
    index = np.arange(HISTORY, len(d.stamps) - STEPS, stride, dtype=np.int64)
    rows = index[:, None] + np.arange(-HISTORY, STEPS + 1)
    stamps = d.stamps[rows]
    good = timing(stamps) & (
        abs(stamps[:, -1] - stamps[:, HISTORY] - 2 * NS) <= 50_000_000
    )
    sealed = blocked(d.controls[rows]).any(axis=1) if hide else np.zeros_like(good)
    keep = good & ~sealed
    counts = dict(
        possible=len(index),
        irregular=int((~good).sum()),
        reserved=int((sealed & good).sum()),
        used=int(keep.sum()),
    )
    return index[keep], counts


def segment(d, index):
    t = index[:, None]
    past = t + np.arange(-HISTORY, 1)
    start = past[:, :-1]
    future = t + np.arange(STEPS + 1)
    interval = future[:, :-1]
    # Build the complete inference packet before constructing training labels.
    history = sensors(d.stamps[past], d.pose[past], d.imu[start], d.controls[start])
    request = Request(history, d.controls[interval].copy())
    a = d.pose[future]
    target = relative(a[:, 1:], a[:, :1])
    twist = (
        relative(a[:, 1:], a[:, :-1])
        / (np.diff(d.stamps[future], axis=1) / NS)[..., None]
    )
    truth = np.concatenate((twist, d.imu[interval]), axis=2)
    return request, target, truth


def load(root, split, *, active=True):
    ids = catalog(split)
    counter = Counter()
    pieces = []
    log = []
    for i, (name, (size, sha)) in enumerate(ids.items()):
        if (name.endswith("__running_state")) != active:
            continue
        f = Path(root) / (name + ".csv")
        if f.is_symlink() or f.stat().st_size != size:
            raise ValueError("unexpected file size or link")
        d = read(f.read_bytes(), size, sha)
        rows, audit = windows(d, 1 if split == "fit" else 5, split in DEVELOPMENT)
        counter.update(audit)
        log.append(dict(index=i, rows=len(d.stamps), **audit))
        if len(rows):
            packet, y, s = segment(d, rows)
            pieces.append(
                [packet.history, packet.control, s, y, np.full_like(rows, i), rows]
            )
    if not pieces:
        raise ValueError("no eligible windows")
    h, c, f, y, r, t = [np.concatenate(v) for v in zip(*pieces, strict=True)]
    return Panel(Request(h, c), f, y, r, t, split, active, dict(**counter, files=log))
