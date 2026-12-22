"""End-to-end validity experiment, through a separately expiring virtual sink."""

from __future__ import annotations

from dataclasses import dataclass

from .clock import Stamp
from .records import Profile, finite, identifier, natural
from .wire import Contract, Frame, Kind, MAX_TIME


@dataclass(frozen=True, slots=True)
class Coverage:
    stamp: Stamp
    forward_m: float
    rear_m: float
    sweep_m: float
    speed_mps: float
    turn_radps: float

    def check(self, now: int, epoch: int, profile: Profile, frame: Frame) -> int:
        """A conservative dry-run screen using *simulated* minimum deceleration.

        Distances measure excess clearance outside an already inflated body.
        Sensors must explicitly cover the request and the previous measured
        direction, including swept space during a turn.
        """
        if (
            self.stamp.error_ms > profile.sync_error_ms
            or self.stamp.age(now, epoch) >= profile.coverage_ms
        ):
            raise ValueError("coverage_age")
        if (
            not finite(
                self.forward_m,
                self.rear_m,
                self.sweep_m,
                self.speed_mps,
                self.turn_radps,
            )
            or min(self.forward_m, self.rear_m, self.sweep_m) < 0
        ):
            raise ValueError("unknown_space")
        v = max(abs(frame.mm_s) / 1000, abs(self.speed_mps))
        w = max(abs(frame.mrad_s) / 1000, abs(self.turn_radps))
        if v > 1.2 or w > 1.8:
            raise ValueError("tracking_limit")
        travel = v * 0.16 + v * v / (2 * 0.8) + 0.055
        turn = 0.75 * (w * 0.16 + w * w / (2 * 2.0)) + 0.055
        if (
            max(frame.mm_s, self.speed_mps) > 0
            and self.forward_m < travel
            or min(frame.mm_s, self.speed_mps) < 0
            and self.rear_m < travel
            or w > 0
            and self.sweep_m < turn
        ):
            raise ValueError("clearance")
        return self.stamp.expires(profile.coverage_ms)


@dataclass(frozen=True, slots=True)
class Report:
    generation: int
    sequence: int
    mm_s: int
    mrad_s: int
    expires: int
    reason: str

    @property
    def eligible(self):
        return self.generation != 0 and self.reason == "eligible"


def held(reason: str) -> Report:
    return Report(0, 0, 0, 0, 0, reason)


@dataclass(frozen=True, slots=True)
class _Write:
    """Private device input. A public audit report cannot be replayed as a write."""

    report: Report
    source_expires: int
    issued: int


class VirtualSink:
    """Device-side expiry remains observable even if no host callback runs."""

    def __init__(self):
        self._output = held("boot")
        self._armed = 0
        self._closes = 0
        self._first_by = 0
        self._source_expires = 0
        self._issued = -1
        self._generation = 0
        self._highest = 0
        self._last = -1
        self._fault = False

    def inhibit(self, reason):
        self._output = held(reason)
        self._generation = 0

    def read(self, now: int) -> Report:
        if (
            self._fault
            or type(now) is not int
            or not self._last <= now <= MAX_TIME
            or now < 0
        ):
            self.inhibit("device_clock")
            self._fault = True
            return self._output
        self._last = now
        expires = self._output.expires if self._output.eligible else self._first_by
        if self._generation and now >= expires:
            self.inhibit("device_expired")
        return self._output

    def arm(self, now, generation: int, *, closes=MAX_TIME, first_by=None):
        self.read(now)
        if (
            self._fault
            or self._generation
            or type(generation) is not int
            or not self._highest < generation <= 2**32 - 1
            or type(closes) is not int
            or not now < closes <= MAX_TIME
        ):
            raise ValueError("device_generation")
        limit = min(now + 150, closes)
        if first_by is None:
            first_by = limit
        if type(first_by) is not int or not now < first_by <= limit:
            raise ValueError("device_generation")
        self._armed, self._closes, self._first_by = now, closes, first_by
        self._generation = self._highest = generation
        self._output = held("await_input")

    def apply(self, now: int, write: _Write) -> Report:
        self.read(now)
        if self._fault:
            return self._output
        if type(write) is not _Write or type(write.report) is not Report:
            self.inhibit("device_rejected")
            return self._output
        report = write.report
        previous = self._output
        if not (
            all(
                type(field) is int
                for field in (
                    report.generation,
                    report.sequence,
                    report.mm_s,
                    report.mrad_s,
                    report.expires,
                    write.source_expires,
                    write.issued,
                )
            )
            and report.eligible
            and self._generation
            and report.generation == self._generation
            and 0 < report.sequence <= 2**32 - 1
            and (
                report.sequence > previous.sequence
                or (
                    report.sequence == previous.sequence
                    and write.source_expires == self._source_expires
                    and (report.mm_s, report.mrad_s) == (previous.mm_s, previous.mrad_s)
                )
            )
            and self._armed <= write.issued <= now
            and self._issued < write.issued
            and write.source_expires <= min(self._closes, write.issued + 150)
            and now < report.expires <= min(write.issued + 40, write.source_expires)
            and abs(report.mm_s) <= 1200
            and abs(report.mrad_s) <= 1800
        ):
            self.inhibit("device_rejected")
        else:
            self._output = report
            self._source_expires = write.source_expires
            self._issued = write.issued
        return self._output


class Gate:
    """One owner and task per grant. Any veto consumes the generation.

    Only the local fixture can start a grant. A received RELEASE is a revoke.
    HOST -> OFFER, PEER -> ACK, PEER -> fresh DRIVE. Each later HEARTBEAT
    advances sequence, never command lifetime. No automatic regrant.
    """

    def __init__(self, profile: Profile, epoch: int):
        self.profile = profile
        self.epoch = natural(epoch, 1)
        self.sink = VirtualSink()
        self.contract: Contract | None = None
        self.task = ""
        self.reason = "boot"
        self._last = -1
        self._highest = 0
        self._sessions = set()
        self._fault = False
        self._ack = -1
        self._sequence = 0
        self._deadline = 0
        self._command: Frame | None = None

    def revoke(self, reason: str) -> Report:
        self.contract = None
        self._command = None
        self._ack = -1
        self._deadline = 0
        self.task = ""
        self.reason = reason
        self.sink.inhibit(reason)
        return held(reason)

    def _advance(self, now):
        if natural(now, 0, MAX_TIME) < self._last:
            self._fault = True
            self.revoke("clock_rewind")
            return
        self._last = now
        output = self.sink.read(now)
        if self.contract:
            if output.reason in ("device_expired", "device_rejected", "device_clock"):
                self.revoke(output.reason)
            elif now >= self._deadline or now >= self.contract.closes:
                self.revoke("lease_expired")

    def authorize(self, now: int, grant: Contract, task: str) -> bytes:
        self._advance(now)
        identifier(task)
        if (
            self.contract
            or self._fault
            or grant.opened != now
            or grant.generation <= self._highest
            or (
                grant.session in self._sessions
                or grant.error_ms > self.profile.sync_error_ms
            )
        ):
            raise ValueError("new local grant and session required")
        self._sessions.add(grant.session)
        self._highest = grant.generation
        self.task = task
        self.contract = grant
        self._sequence = 0
        self._deadline = min(grant.closes, now + self.profile.intent_ms)
        self.reason = "await_ack"
        return grant.offer().encode()

    def receive(self, now: int, data: bytes) -> str:
        self._advance(now)
        try:
            frame = Frame.decode(data)
        except (ValueError, TypeError):
            return self.revoke("invalid_frame").reason
        if frame.kind in (Kind.STOP, Kind.RELEASE):
            return self.revoke(frame.kind.name.lower()).reason
        if not self.contract:
            return self.reason
        if frame.kind == Kind.OFFER or (frame.kind == Kind.ACK) != (self._ack < 0):
            return self.revoke("handshake").reason
        try:
            deadline = self.contract.deadline(
                frame,
                now,
                self._sequence,
                after=max(self._ack, 0),
                ceiling=self.profile.intent_ms,
            )
            if frame.kind == Kind.ACK:
                self.sink.arm(
                    now,
                    frame.generation,
                    closes=self.contract.closes,
                    first_by=deadline,
                )
                self._ack = now
                self._deadline = deadline
                self.reason = "await_input"
            elif frame.kind == Kind.DRIVE:
                self._command = frame
                self._deadline = deadline
                self.reason = "pending"
            self._sequence = frame.sequence
        except ValueError as exc:
            self.revoke(str(exc))
        return self.reason

    def decide(
        self,
        now: int,
        task: str,
        coverage: Coverage | None,
        *,
        permit: bool,
        link: bool = True,
        prerequisite_until: int | None = None,
    ) -> Report:
        self._advance(now)
        if not self.contract:
            return held(self.reason)
        if link is not True or permit is not True or task != self.task:
            return self.revoke("link_loss" if not link else "permit_revoked")
        if not self._command:
            return held(self.reason)
        if coverage is None:
            return self.revoke("missing_coverage")
        try:
            valid = coverage.check(now, self.epoch, self.profile, self._command)
            if prerequisite_until is not None:
                valid = min(valid, natural(prerequisite_until))
                if now >= valid:
                    raise ValueError("prerequisite_expired")
        except ValueError as exc:
            return self.revoke(str(exc))
        frame = self._command
        result = self.sink.apply(
            now,
            _Write(
                Report(
                    frame.generation,
                    frame.sequence,
                    frame.mm_s,
                    frame.mrad_s,
                    min(valid, self._deadline, now + 40),
                    "eligible",
                ),
                self._deadline,
                now,
            ),
        )
        if not result.eligible:
            return self.revoke(result.reason)
        self.reason = "eligible"
        return result
