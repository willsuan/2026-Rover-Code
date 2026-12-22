"""Verification of assisted fixture servicing and disconnected changeover."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from ..clock import Stamp
from ..records import canonical, finite, identifier, natural, digest


@dataclass(frozen=True, slots=True)
class Handoff:
    stamp: Stamp
    generation: int
    event: str
    observer: str
    profile: str
    ok: bool


@dataclass(frozen=True, slots=True)
class Profile:
    epoch: int
    generation: int
    tool: str
    calibration: str
    max_force_n: float
    max_torque_nm: float

    def __post_init__(self):
        natural(self.epoch, 1)
        natural(self.generation, 1)
        identifier(self.tool)
        identifier(self.calibration)
        if (
            not finite(self.max_force_n, self.max_torque_nm)
            or min(self.max_force_n, self.max_torque_nm) <= 0
        ):
            raise ValueError("unknown_limits")

    @property
    def fingerprint(self):
        return digest(canonical(asdict(self)))


class Changeover:
    """Every new profile revokes eligibility before accepting new evidence."""

    requirements = (
        ("revoke", "arbiter"),
        ("rest", "encoders"),
        ("mount", "operator"),
        ("reference", "joint-sensor"),
        ("calibration", "fixture-check"),
        ("stream", "video-monitor"),
        ("mode-visible", "display"),
    )

    def __init__(self, ms, previous, profile):
        self.start = natural(ms)
        self.profile = profile
        if profile.generation != natural(previous, 1) + 1:
            raise ValueError("wrong_generation")
        self.evidence = []
        self.reason = ""
        self.last = self.start - 1
        self.clock = self.start
        self.consumed = False

    def present(self, ms, proof: Handoff):
        if self.reason or len(self.evidence) == len(self.requirements):
            raise ValueError("closed_changeover")
        try:
            if (
                natural(ms) < self.clock
                or ms - self.start >= 600000
                or proof.stamp.ms < self.start
                or proof.stamp.ms <= self.last
                or proof.stamp.age(ms, self.profile.epoch) >= 80
                or proof.ok is not True
                or (proof.event, proof.observer)
                != self.requirements[len(self.evidence)]
                or proof.profile != self.profile.fingerprint
                or natural(proof.generation, 1) != self.profile.generation
            ):
                raise ValueError("invalid_handoff")
        except (ValueError, TypeError, AttributeError):
            self.reason = "handoff_held"
            raise ValueError(self.reason) from None
        self.clock = ms
        self.last = proof.stamp.ms
        self.evidence.append(proof)

    def ready(self, ms):
        return bool(
            not self.consumed
            and not self.reason
            and ms >= self.clock
            and len(self.evidence) == len(self.requirements)
            and self.last <= natural(ms)
            and ms - self.last < 2000
        )


@dataclass(frozen=True, slots=True)
class Control:
    tool: str
    unit: str
    start: float
    end: float
    tolerance: float
    outcome: str
    returns: bool = False
    inventory: str | None = None


# Virtual control travel and independent indicator labels. All displacement,
# torque and force values are assumptions solely for the synthetic tests.
CONTROLS = {
    "drawer-open": Control("clamp", "m", 0.0, 0.120, 0.003, "open", inventory="empty"),
    "drawer-close": Control(
        "clamp", "m", 0.120, 0.0, 0.003, "seated", inventory="case-seated"
    ),
    "latch": Control("clamp", "rad", 0.0, 0.70, 0.035, "released"),
    "panel": Control("clamp", "rad", 0.0, 1.12, 0.035, "panel-open"),
    "button": Control("probe", "m", 0.0, 0.004, 0.0006, "lamp-on", True),
    "toggle": Control("probe", "rad", -0.3, 0.3, 0.03, "switched"),
    "dial": Control("clamp", "rad", 0.0, 0.8, 0.025, "setting-B"),
    "valve": Control("clamp", "rad", 0.0, math.pi / 2, 0.035, "quarter-turn"),
    "connector": Control("clamp", "m", 0.0, 0.024, 0.0015, "engaged"),
}


@dataclass(frozen=True, slots=True)
class Reading:
    stamp: Stamp
    sequence: int
    video_stamp: Stamp
    profile: str
    control: str
    travel: float
    unit: str
    force_n: float
    torque_nm: float
    alignment_m: float
    speed: float
    operator_present: bool
    base_still: bool
    referenced: bool
    clear: bool
    tip_free: bool
    indicator: str
    indicator_source: str
    inventory: str | None = None


class Service:
    def __init__(self, now, change: Changeover, control):
        if (
            not change.ready(now)
            or control not in CONTROLS
            or CONTROLS[control].tool != change.profile.tool
        ):
            raise ValueError("profile_unready")
        change.consumed = True
        self.profile = change.profile
        self.control = control
        self.spec = CONTROLS[control]
        self.start = natural(now)
        self.phase = "observe"
        self.last = now - 1
        self.capture = now - 1
        self.sequence = 0
        self.stable = None
        self.reason = ""
        self.transitions = []
        self.peak_force = 0.0
        self.peak_torque = 0.0

    def _change(self, now, name):
        self.transitions.append([now, self.phase, name])
        self.phase = name

    def tick(self, now):
        if self.phase not in ("held", "verified") and (
            type(now) is not int
            or now < self.last
            or now - self.capture >= 100
            or now - self.start >= 30000
        ):
            self.reason = "clock_or_gap"
            self._change(self.last, "held")
        if self.phase not in ("held", "verified"):
            self.last = now
        return self.phase

    def update(self, now, x):
        if self.tick(now) in ("held", "verified"):
            return self.phase
        self.last = now
        try:
            s = self.spec
            if (
                not isinstance(x, Reading)
                or x.stamp.age(now, self.profile.epoch) >= 60
                or x.video_stamp.age(now, self.profile.epoch) >= 90
                or x.stamp.ms <= self.capture
                or natural(x.sequence, 1) <= self.sequence
                or x.profile != self.profile.fingerprint
                or x.control != self.control
                or x.unit != s.unit
            ):
                raise ValueError("stale_or_mismatched")
            self.capture = x.stamp.ms
            self.sequence = x.sequence
            if any(
                v is not True
                for v in (x.base_still, x.referenced, x.operator_present, x.clear)
            ):
                raise ValueError("intervention")
            if (
                not finite(x.force_n, x.torque_nm, x.alignment_m, x.travel, x.speed)
                or not 0 <= x.force_n <= self.profile.max_force_n
                or not 0 <= x.torque_nm <= self.profile.max_torque_nm
                or not 0 <= x.alignment_m <= 0.002
                or type(x.tip_free) is not bool
                or x.travel < min(s.start, s.end) - s.tolerance
                or x.travel > max(s.start, s.end) + s.tolerance
            ):
                raise ValueError("envelope")
            if s.inventory is not None and s.inventory != x.inventory:
                raise ValueError("drawer_occupancy")
            if x.indicator_source != "fixture-sensor":
                raise ValueError("dependent_witness")
            self.peak_force = max(self.peak_force, x.force_n)
            self.peak_torque = max(self.peak_torque, x.torque_nm)
            if self.phase == "observe":
                if (
                    not x.tip_free
                    or abs(x.travel - s.start) > s.tolerance
                    or x.indicator != "initial"
                    or x.force_n > 0.1
                ):
                    raise ValueError("initial_state")
                self._change(now, "engage")
            elif self.phase == "engage":
                if (
                    x.tip_free
                    or x.force_n < 0.2
                    or abs(x.travel - s.start) > s.tolerance
                ):
                    raise ValueError("unmeasured_contact")
                self._change(now, "travel")
            elif self.phase == "travel":
                if x.tip_free or x.force_n < 0.1:
                    raise ValueError("lost_contact")
                if abs(x.travel - s.end) <= s.tolerance:
                    self._change(now, "withdraw")
            elif self.phase == "withdraw":
                if x.tip_free:
                    self._change(now, "witness")
            elif self.phase == "witness":
                required = s.start if s.returns else s.end
                if (
                    not x.tip_free
                    or x.indicator != s.outcome
                    or abs(x.speed) > 0.01
                    or x.force_n > 0.1
                    or x.torque_nm > 0.02
                    or abs(x.travel - required) > s.tolerance
                ):
                    raise ValueError("unconfirmed_result")
                if self.stable is None:
                    self.stable = x.stamp.ms
                if x.stamp.ms - self.stable >= 160:
                    self._change(now, "verified")
        except (ValueError, TypeError, AttributeError) as exc:
            self.reason = str(exc) if str(exc).isidentifier() else "bad_evidence"
            self._change(now, "held")
        return self.phase
