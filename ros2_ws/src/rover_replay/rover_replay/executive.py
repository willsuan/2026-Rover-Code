"""Single-process resource arbitration for dry runs. No actuator interface."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .clock import Stamp
from .records import Journal, identifier, natural

# Atomic acquisitions, never waits. Each arm operation occupies the base.
SKILLS = {
    "post": ("base", "front_camera"),
    "retrace": ("base", "front_camera"),
    "follow": ("base", "front_camera"),
    "come": ("base", "front_camera", "load"),
    "stay": ("base",),
    "type": ("arm", "base", "tip_camera"),
    "pickup": ("arm", "base", "load", "tip_camera"),
    "transfer": ("arm", "base", "load", "tip_camera"),
    "carry": ("base", "front_camera", "load"),
    "release": ("arm", "base", "load", "tip_camera"),
    "service": ("arm", "base", "tip_camera"),
    "site": ("base", "front_camera", "instrument"),
    "log": ("journal_export",),
}
WITNESS = {
    "post": "clearance",
    "retrace": "waypoint",
    "follow": "separation",
    "come": "separation",
    "stay": "hold",
    "type": "display",
    "pickup": "retention",
    "transfer": "placement",
    "release": "detachment",
    "carry": "destination",
    "site": "manifest",
    "service": "response",
    "log": "digest",
}


class Phase(str, Enum):
    ACTIVE = "active"
    VERIFY = "verify"
    CANCELING = "canceling"
    VERIFIED = "verified"
    CANCELED = "canceled"
    ABORTED = "aborted"


@dataclass(slots=True)
class Task:
    skill: str
    start: int
    deadline: int
    generation: int
    phase: Phase = Phase.ACTIVE
    reason: str = ""
    events: list[str] = field(default_factory=list)
    hold_since: int | None = None


@dataclass(frozen=True, slots=True)
class Proof:
    task_id: str
    generation: int
    stamp: Stamp
    kind: str
    sample_id: str
    valid: bool


class Executive:
    """A terminal report requires measured rest after the hold transition.

    Cancellation or timeout invalidates the permit immediately. Resource
    locks persist until acknowledgement. An unresolved stop blocks reuse.
    """

    def __init__(self, journal: Journal):
        self.journal = journal
        self.tasks: dict[str, Task] = {}
        self.locks: dict[str, str] = {}
        self._generation = 0
        self._last_ms = -1
        self.inhibited = False
        self._samples = set()

    def _time(self, now):
        if natural(now) < self._last_ms:
            self.inhibited = True
            raise ValueError("new executive required after clock rewind")
        self._last_ms = now

    def _record(self, now, task_id):
        t = self.tasks[task_id]
        t.events.append(
            self.journal.emit(
                now,
                "executive",
                t.phase.value,
                dict(
                    task=task_id,
                    skill=t.skill,
                    generation=t.generation,
                    reason=t.reason,
                    resources=sorted(k for k, v in self.locks.items() if v == task_id),
                ),
                t.events[-1:],
            )
        )

    def start(
        self, now: int, task_id: str, skill: str, timeout_ms: int, *, origin: str
    ) -> int:
        self.tick(now)
        identifier(task_id)
        natural(timeout_ms, 1, 3_600_000)
        if self.inhibited or origin != "fixture" or skill not in SKILLS:
            raise ValueError("inhibited or unregistered request")
        if task_id in self.tasks or set(SKILLS[skill]) & self.locks.keys():
            raise ValueError("duplicate task or occupied resource")
        self._generation += 1
        self.tasks[task_id] = Task(skill, now, now + timeout_ms, self._generation)
        self.locks.update(dict.fromkeys(SKILLS[skill], task_id))
        self._record(now, task_id)
        return self._generation

    def tick(self, now: int):
        self._time(now)
        for key in sorted(set(self.locks.values())):
            t = self.tasks[key]
            if now >= t.deadline and t.phase in (Phase.ACTIVE, Phase.VERIFY):
                self._hold(now, key, "deadline")

    def permits(self, now: int, task_id: str, generation: int) -> bool:
        self.tick(now)
        t = self.tasks.get(task_id)
        return bool(
            not self.inhibited
            and t
            and t.phase == Phase.ACTIVE
            and t.generation == generation
        )

    def _hold(self, now, task_id, reason):
        t = self.tasks[task_id]
        if t.phase in (Phase.ACTIVE, Phase.VERIFY):
            t.phase = Phase.CANCELING if reason else Phase.VERIFY
            t.reason = reason
            t.hold_since = now
            self._record(now, task_id)

    def cancel(self, now: int, task_id: str, reason: str = "cancel"):
        self.tick(now)
        self._hold(now, task_id, identifier(reason))

    def stop(self, now: int, reason: str = "global_stop"):
        self.tick(now)
        self.inhibited = True
        for task_id in sorted(set(self.locks.values())):
            self._hold(now, task_id, identifier(reason))

    def verify(self, now: int, task_id: str):
        self.tick(now)
        if self.tasks[task_id].phase != Phase.ACTIVE:
            raise ValueError("no active task")
        self._hold(now, task_id, "")

    def acknowledge(
        self, now: int, task_id: str, rest: Proof, outcome: Proof | None = None
    ) -> Phase:
        self.tick(now)
        t = self.tasks[task_id]
        if t.phase not in (Phase.VERIFY, Phase.CANCELING) or t.hold_since is None:
            raise ValueError("hold required first")
        proofs = [(rest, "rest")]
        if t.phase == Phase.VERIFY:
            if outcome is None:
                raise ValueError("missing independent outcome")
            proofs.append((outcome, WITNESS[t.skill]))
        distinct = set()
        for proof, kind in proofs:
            sample = identifier(proof.sample_id)
            if (
                proof.task_id != task_id
                or proof.generation != t.generation
                or proof.valid is not True
                or proof.kind != kind
                or proof.stamp.ms <= t.hold_since
                or proof.stamp.age(now, self.journal.run.epoch) >= 100
                or sample in self._samples
                or sample in distinct
            ):
                raise ValueError("invalid, duplicate or stale witness")
            distinct.add(sample)
        self._samples.update(distinct)
        for proof, kind in proofs:
            t.events.append(
                self.journal.emit(
                    now,
                    "witness",
                    kind,
                    dict(task=task_id, sample=proof.sample_id, captured=proof.stamp.ms),
                    t.events[-1:],
                )
            )
        for resource in SKILLS[t.skill]:
            del self.locks[resource]
        t.phase = (
            Phase.VERIFIED
            if not t.reason
            else Phase.CANCELED
            if t.reason == "cancel"
            else Phase.ABORTED
        )
        self._record(now, task_id)
        return t.phase
