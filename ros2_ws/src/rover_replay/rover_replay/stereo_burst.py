"""Associate recorded stereo with triggers and measured motion at exposure.

This offline gate returns sensor data, never permission to move. Receipts
must be recorded separately at capture, before queueing processed packets.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import numpy as np

from .clock import Stamp
from .records import digest, finite, identifier, natural


@dataclass(frozen=True, slots=True)
class Stream:
    """A calibrated, rectified left-camera disparity stream."""

    serial: str
    calibration: str
    frame: str
    rows: int
    cols: int
    units_per_pixel: int

    def __post_init__(self):
        for s in (self.serial, self.calibration, self.frame):
            identifier(s)
        natural(self.rows, 1, 4096)
        natural(self.cols, 1, 8192)
        natural(self.units_per_pixel, 1, 1024)


@dataclass(frozen=True, slots=True)
class Trigger:
    session: str
    stream: Stream
    sequence: int
    left: Stamp
    right: Stamp

    def __post_init__(self):
        identifier(self.session)
        natural(self.sequence, 1)
        if not isinstance(self.stream, Stream) or not all(
            isinstance(t, Stamp) for t in (self.left, self.right)
        ):
            raise ValueError("malformed stereo trigger")


@dataclass(frozen=True, slots=True)
class Exposure:
    trigger: Trigger
    payload: bytes
    received_ms: int

    def __post_init__(self):
        natural(self.received_ms)
        if not isinstance(self.trigger, Trigger) or type(self.payload) is not bytes:
            raise ValueError("stereo packet")
        s = self.trigger.stream
        if len(self.payload) != 2 * s.rows * s.cols:
            raise ValueError("wrong disparity size")

    @classmethod
    def capture(cls, trigger, frame, received_ms):
        s = trigger.stream
        if (
            not isinstance(frame, np.ndarray)
            or frame.shape != (s.rows, s.cols)
            or frame.dtype != np.dtype("<u2")
        ):
            raise ValueError("expected uint16 rectified disparity")
        return cls(trigger, frame.tobytes(order="C"), received_ms)


@dataclass(frozen=True, slots=True)
class Witness:
    """Independent capture index plus a time-aligned six-wheel and IMU sample."""

    trigger: Trigger
    sha256: str
    measured: Stamp
    received_ms: int
    wheel_rad_s: tuple[float, ...]
    yaw_rad_s: float
    requested_m_s: tuple[float, float]

    def __post_init__(self):
        if (
            not isinstance(self.trigger, Trigger)
            or not isinstance(self.measured, Stamp)
            or not isinstance(self.sha256, str)
            or not re.fullmatch("[0-9a-f]{64}", self.sha256)
        ):
            raise ValueError("stereo receipt")
        natural(self.received_ms)
        if (
            type(self.wheel_rad_s) is not tuple
            or len(self.wheel_rad_s) != 6
            or type(self.requested_m_s) is not tuple
            or len(self.requested_m_s) != 2
            or not finite(*self.wheel_rad_s, self.yaw_rad_s, *self.requested_m_s)
        ):
            raise ValueError("burst motion evidence")


@dataclass(frozen=True, slots=True)
class Associated:
    first: Trigger
    latest: Trigger
    checked_ms: int
    expires_ms: int
    frames: np.ndarray

    def current(self, *, now_ms, latest):
        """Also check at consumption. Processing latency cannot renew a frame."""
        if (
            latest != self.latest
            or not self.checked_ms <= natural(now_ms) < self.expires_ms
        ):
            raise ValueError("expired or superseded stereo observations")
        return self.frames


class StationaryGate:
    """One instance per recorded session, stream and uninterrupted clock epoch.

    An attempt consumes the expected sequence range, even on a mismatch.
    New epochs and restarts require new independently established anchors.
    """

    def __init__(self, session, stream, epoch, *, frames=5):
        self.session = identifier(session)
        self.epoch = natural(epoch, 1)
        if not isinstance(stream, Stream):
            raise ValueError("expected camera stream")
        self.stream = stream
        self.frames = natural(frames, 1, 16)
        self.last = 0
        self.checked_ms = 0

    def take(self, packets, witnesses, *, latest, now_ms):
        """Require a complete ordered window ending at an external trigger."""
        natural(now_ms, self.checked_ms)
        if (
            not isinstance(latest, Trigger)
            or latest.session != self.session
            or latest.stream != self.stream
            or latest.left.epoch != self.epoch
            or latest.right.epoch != self.epoch
        ):
            raise ValueError("unrecognized stereo stream or epoch")
        first = latest.sequence - self.frames + 1
        if first <= self.last:
            raise ValueError("reused exposure sequence")
        self.last = latest.sequence
        self.checked_ms = now_ms
        if len(packets) != self.frames or len(witnesses) != self.frames:
            raise ValueError("incomplete stereo burst")
        if not isinstance(packets[-1], Exposure) or packets[-1].trigger != latest:
            raise ValueError("wrong terminal trigger")
        last_end = -1
        last_received = (-1, -1)
        expiry = now_ms + 100
        identities = set()
        ordered = []
        for i, (packet, evidence) in enumerate(zip(packets, witnesses, strict=True)):
            if not isinstance(packet, Exposure) or not isinstance(evidence, Witness):
                raise ValueError("missing packet or motion evidence")
            t = packet.trigger
            if (
                t.session != self.session
                or t.stream != self.stream
                or t.sequence != first + i
                or t != evidence.trigger
            ):
                raise ValueError("capture association")
            stamps = (t.left, t.right, evidence.measured)
            for stamp in stamps:
                stamp.age(now_ms, self.epoch)
                expiry = min(expiry, stamp.expires(100))
            begins = min(t.ms - t.error_ms for t in stamps)
            ends = max(t.ms + t.error_ms for t in stamps)
            if begins < 0 or begins <= last_end or ends - begins > 10:
                raise ValueError("uncertain order or sensor skew")
            last_end = ends
            reads = (packet.received_ms, evidence.received_ms)
            if (
                not max(t.left.ms + t.left.error_ms, t.right.ms + t.right.error_ms)
                <= reads[0]
                <= now_ms
                or not evidence.measured.ms + evidence.measured.error_ms
                <= reads[1]
                <= now_ms
                or any(b < a for a, b in zip(last_received, reads))
            ):
                raise ValueError("stereo receipt time")
            last_received = reads
            if (
                max(map(abs, evidence.wheel_rad_s)) > 0.30
                or abs(evidence.yaw_rad_s) > 0.06
                or any(evidence.requested_m_s)
            ):
                raise ValueError("motion in stationary burst")
            key = digest(packet.payload)
            if key != evidence.sha256:
                raise ValueError("disparity payload changed after capture")
            if key in identities:
                raise ValueError("repeated disparity payload")
            identities.add(key)
            view = np.frombuffer(packet.payload, "<u2")
            if not view.any():
                raise ValueError("blank disparity exposure")
            ordered.append(packet.payload)
        if now_ms >= expiry:
            raise ValueError("stale stereo exposure")
        frames = np.frombuffer(b"".join(ordered), "<u2").reshape(
            self.frames, self.stream.rows, self.stream.cols
        )
        return Associated(packets[0].trigger, latest, now_ms, expiry, frames)
