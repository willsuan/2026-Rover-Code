"""Read pre-aligned six-encoder traces and optional independent SE(2) labels.

There is no actuator adapter in this module. A replay uses the recorded
requests as the intended open-loop plan. It does not know the future policy.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import io

import numpy as np

from rover_replay.identification import COLUMNS, load_trace
from rover_replay.records import digest

from .episodes import BLOCK, END, HISTORY
from .observations import Query, observed, block_commands, relative

POSE_HEADER = ("end_ms", "x_m", "y_m", "yaw_rad")
SENSOR_HEADER = (*COLUMNS[:9], "gyro_radps")


def sensor_rows(raw: bytes):
    """Accept aligned speed requests and wheel/yaw observations without XY truth.

    The original identification format contains external speed, which is
    deliberately unused here. Do not require it from a sensor-only capture.
    """
    rows = csv.reader(io.StringIO(raw.decode("utf-8")), strict=True)
    header = tuple(next(rows, ()))
    if header == COLUMNS:
        full = load_trace(raw)
        data = np.column_stack((full[:, :9], full[:, 10]))
    elif header == SENSOR_HEADER:
        data = np.asarray([[float(x) for x in row] for row in rows], dtype=float)
    else:
        raise ValueError("sensor header or units")
    if (
        data.ndim != 2
        or data.shape[1] != len(SENSOR_HEADER)
        or not len(data)
        or not np.isfinite(data).all()
        or data[0, 0] < 0
        or not np.equal(data[:, 0], np.floor(data[:, 0])).all()
        or np.max(abs(data[:, 1:3])) > 1.200001
        or np.max(abs(data[:, 3:9])) > 20
        or np.max(abs(data[:, 9])) > 8
    ):
        raise ValueError("invalid sensor timestamp or rate")
    return data


def pose_reference(raw, ticks):
    rows = csv.reader(io.StringIO(raw.decode("utf-8")), strict=True)
    if tuple(next(rows, ())) != POSE_HEADER:
        raise ValueError("expected independent pose with end timestamps")
    data = np.array([[float(v) for v in row] for row in rows])
    if (
        data.shape != (len(ticks), 4)
        or not np.isfinite(data).all()
        or not np.array_equal(data[:, 0], ticks + 20)
    ):
        raise ValueError("pose tick alignment")
    pose = data[:, 1:].copy()
    pose[:, 2] = np.unwrap(pose[:, 2])
    # Jump detection in the local projection. Bounds are deliberately loose
    # relative to the simulator. No interpolation is attempted across a jump.
    step = np.diff(pose, axis=0)
    if (
        np.max(np.linalg.norm(step[:, :2], axis=1)) > 0.14
        or np.max(abs(step[:, 2])) > 0.25
    ):
        raise ValueError("pose discontinuity")
    return pose


@dataclass(frozen=True)
class Capture:
    source_sha256: str
    pose_sha256: str | None
    source: str
    start_ms: np.ndarray
    query: Query
    path: np.ndarray | None
    heldout_rates: np.ndarray
    heldout_yaw_rate: np.ndarray
    unused_ticks: int


def import_capture(raw: bytes, *, source: str, pose: bytes | None = None):
    """Extract consecutive disjoint four-second windows with known requests."""
    if source not in ("synthetic", "bench", "field"):
        raise ValueError("declare recording provenance")
    rows = sensor_rows(raw)
    if len(rows) < END or not (np.diff(rows[:, 0]) == 20).all() or rows[-1, 0] > 2**52:
        raise ValueError("need at least four seconds at 50 Hz")
    n = len(rows) // END
    cut = n * END
    ticks = rows[:cut].reshape(n, END, -1)
    history = observed(
        ticks[:, :HISTORY, 1:3], ticks[:, :HISTORY, 3:9], ticks[:, :HISTORY, 9]
    )
    q = Query(history, block_commands(ticks[:, HISTORY:, 1:3]))
    q.validate()
    end = slice(HISTORY + BLOCK - 1, None, BLOCK)
    path = None
    if pose is not None:
        p = pose_reference(pose, rows[:, 0])[:cut].reshape(n, END, 3)
        path = relative(p[:, end], p[:, HISTORY - 1])
    return Capture(
        digest(raw),
        digest(pose) if pose is not None else None,
        source,
        ticks[:, HISTORY, 0].astype(np.int64),
        q,
        path,
        ticks[:, end, 3:9].copy(),
        ticks[:, end, 9].copy(),
        len(rows) - cut,
    )


def reference_csv(path, first_ms=0):
    """Serialize simulated end poses. Exclude the initial rest state."""
    if (
        type(first_ms) is not int
        or first_ms < 0
        or path.ndim != 2
        or path.shape[1] != 3
    ):
        raise ValueError("pose export")
    buf = io.StringIO()
    out = csv.writer(buf, lineterminator="\n")
    out.writerow(POSE_HEADER)
    for i, point in enumerate(path[1:], 1):
        out.writerow([first_ms + 20 * i, *point])
    return buf.getvalue().encode()
