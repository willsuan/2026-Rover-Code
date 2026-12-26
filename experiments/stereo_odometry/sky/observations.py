"""Read the camera, known launch orientation and raw asynchronous direction logs."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .. import attitude, aiding, devon
from ..trails import record


def launch(root, first):
    values = [
        line.split()
        for line in devon.log(root, "known-orientations")
        if int(line.split()[0]) == first
    ]
    if len(values) != 1 or len(values[0]) != 5:
        raise ValueError("one known orientation required")
    v = np.asarray(values[0][1:], float)
    norm = float(np.linalg.norm(v[:3]))
    if not np.isfinite(v).all() or abs(norm - 1) > 1.0e-5:
        raise ValueError("unknown launch orientation")
    return attitude.exp(-v[:3] * (v[3] / norm))


@dataclass(frozen=True)
class Session:
    section: int
    reader: str
    inputs: str
    initial: np.ndarray
    stamps: tuple
    turns: tuple
    events: tuple
    span: int
    break_reason: str | None

    @property
    def intervals(self):
        return len(self.turns)


def open_session(root, folder, route, method):
    rows, identity = record.load(folder, route, method)
    times = route.times(root)
    if [x["stamp_us"] for x in rows] != times:
        raise ValueError("camera time disagreement")
    first = launch(root, route.first)
    increments = []
    stopped = None
    for i, x in enumerate(rows[1:], 1):
        gap = times[i] - times[i - 1] > record.capture.GAP
        if gap != (x["reason"] == "capture_gap"):
            raise ValueError("unexplained gap")
        if not x["accepted"]:
            stopped = x["reason"]
            break
        t = np.asarray(x["transform"], float)
        if (
            t.shape != (4, 4)
            or not np.isfinite(t).all()
            or not np.array_equal(t[3], [0, 0, 0, 1])
            or np.linalg.det(t[:3, :3]) < 0.99999
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1.0e-6)
        ):
            raise ValueError("wrong camera increment")
        t.flags.writeable = False
        increments.append(t)
    t = tuple(times[: len(increments) + 1])
    raw = aiding.observations(root, t)
    first.flags.writeable = False
    return Session(
        route.number,
        method,
        identity,
        first,
        t,
        tuple(increments),
        tuple(raw),
        len(rows) - 1,
        stopped,
    )


def intervals(session, events):
    j = 0
    for i, delta in enumerate(session.turns):
        t = session.stamps[i + 1]
        k = j
        while j < len(events) and events[j].time_us <= t:
            j += 1
        yield t, delta, events[k:j]
    if j != len(events) and session.intervals:
        raise ValueError("event after the connected stream")
