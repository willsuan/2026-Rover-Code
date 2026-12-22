"""Event-time serial queue rehearsal. No RF device, sockets or field protocol."""

from __future__ import annotations

from dataclasses import dataclass
from collections import deque
import heapq
import math
import random

from .wire import Frame, Contract, Kind, Source, SIZE
from .guard import Gate, Coverage
from .clock import Stamp
from .records import natural, Profile


@dataclass(frozen=True, slots=True)
class Budget:
    bps: int
    propagation_ms: int
    jitter_ms: int
    cadence_ms: int

    def __post_init__(self):
        natural(self.bps, 1000, 10000000)
        natural(self.propagation_ms, 1, 200)
        natural(self.jitter_ms, 0, 90)
        natural(self.cadence_ms, 20, 200)

    def duration(self, n):
        # One start bit and one stop bit per octet, all times rounded up.
        return (natural(n, 1) * 10000 + self.bps - 1) // self.bps


BUDGETS = {
    "fast": Budget(57600, 3, 3, 50),
    "medium": Budget(19200, 4, 4, 50),
    "narrow": Budget(9600, 4, 4, 80),
}
FAULTS = (
    "none",
    "link_loss",
    "heartbeats",
    "host_stall",
    "stop",
    "command_gap",
    "late",
    "coverage",
)


@dataclass(frozen=True, slots=True)
class Item:
    kind: str
    stamp: int
    size: int
    data: bytes = b""
    final: bool = True
    payload: int | None = None


class Queue:
    """Compare FIFO with replaceable media and reserved command time."""

    def __init__(self, budget, policy):
        if policy not in ("fifo", "reserve"):
            raise ValueError("policy")
        self.policy = policy
        self.budget = budget
        self.fifo = deque()
        self.slots = {}
        self.replaced = 0
        self.busy = 0
        self.bytes = {"command": 0, "status": 0, "preview": 0}
        self.media_completed = 0
        self.peak = 0

    def add(self, item):
        if self.policy == "fifo":
            self.fifo.append(item)
        else:
            if item.kind in self.slots:
                self.replaced += 1
            self.slots[item.kind] = item
        self.peak = max(self.peak, len(self.fifo) + len(self.slots))

    def transmit(self, ms, next_command):
        if ms < self.busy:
            return None
        if self.policy == "fifo":
            if not self.fifo:
                return None
            item = self.fifo.popleft()
        elif "command" in self.slots:
            item = self.slots.pop("command")
        else:
            room = (next_command - ms) * self.budget.bps // 10000
            status = self.slots.get("status")
            if status and room >= status.size:
                item = self.slots.pop("status")
            elif "preview" in self.slots and room >= 9:
                # Account for a four-byte virtual fragment header. Only one
                # preview is pending. Newer images replace partial old ones.
                media = self.slots.pop("preview")
                n = min(48, media.size, room - 4)
                item = Item(
                    "preview", media.stamp, n + 4, final=n == media.size, payload=n
                )
                if n < media.size:
                    self.slots["preview"] = Item("preview", media.stamp, media.size - n)
                else:
                    self.media_completed += 1
            else:
                return None
        self.busy = ms + self.budget.duration(item.size)
        self.bytes[item.kind] += item.size
        if item.kind == "preview" and self.policy == "fifo":
            self.media_completed += 1
        return item


def rehearse(
    seed=813,
    fault="none",
    *,
    budget=BUDGETS["medium"],
    policy="reserve",
    detail=False,
    media_bytes=720,
    align=False,
):
    """Run a short virtual trace with a bounded data path and no automatic regrant."""
    natural(media_bytes, 0, 10000)
    if fault not in FAULTS or not isinstance(budget, Budget):
        raise ValueError("scenario")
    rng = random.Random(natural(seed))
    q = Queue(budget, policy)
    gate = Gate(Profile.read(), 1)
    total = 5100
    grant = Contract(11, 1, 1, Source.TELEOP, 0, total + 500, 0, 1, 0, total + 500)
    offer = gate.authorize(0, grant, "radio")

    # The command source waits the full declared return-path bound after
    # sending its acknowledgement. A clock mapping and a real handshake
    # would have to be established by both ends of a deployed protocol.
    def propagation():
        return budget.propagation_ms + rng.randint(0, budget.jitter_ms)

    ack_sent = budget.duration(len(offer)) + propagation() + 3
    ack = Frame(Kind.ACK, 11, 1, 1, 1, ack_sent, 150, grant.source)
    ack_rx = ack_sent + budget.duration(SIZE) + propagation()
    gate.receive(ack_rx, ack.encode())
    start = (
        ack_sent + budget.duration(SIZE) + budget.propagation_ms + budget.jitter_ms + 4
    )
    if align:
        # Condition only on the declared transport ceiling and the known
        # virtual 20 ms receiver phase, never on sampled propagation draws.
        bound = budget.duration(SIZE) + budget.propagation_ms + budget.jitter_ms + 2
        start += (-(start + bound)) % 20
    fault_at = start + 30 * budget.cadence_ms
    if fault_at > total - 950:
        fault_at = start + max(1, 2100 // budget.cadence_ms) * budget.cadence_ms
    resume = fault_at + 650
    next_command = start
    seq = 1
    inflight = []
    wait = []
    packet_count = 0
    issued = {}
    delay = []
    statuses = []
    pictures = []
    assembled = {}
    command_age = 0
    held = []
    transitions = []
    trace = []
    first = None
    last = None
    used = 0
    upstream_drops = 0
    previous = None
    obsolete = 0
    stale_applied = 0
    stop_seen = None
    for ms in range(ack_rx + 1, total):
        disturbed = fault_at <= ms < resume
        link = not (fault == "link_loss" and disturbed)
        scheduled = not (fault == "host_stall" and disturbed)
        if ms == next_command:
            next_command += budget.cadence_ms
            if not (fault == "command_gap" and disturbed):
                seq += 1
                kind = Kind.DRIVE
                if ms >= fault_at and fault == "heartbeats":
                    kind = Kind.HEARTBEAT
                if ms == fault_at and fault == "stop":
                    kind = Kind.STOP
                frame = Frame(
                    kind,
                    11,
                    1,
                    1,
                    seq,
                    ms,
                    150,
                    Source.TELEOP,
                    250 if kind == Kind.DRIVE else 0,
                )
                if kind == Kind.DRIVE:
                    issued[seq] = ms
                q.add(Item("command", ms, SIZE, frame.encode()))
        if ms >= start and (ms - start) % 200 == 0:
            # A separate 23 byte reverse status load, not decoded as v3.
            q.add(Item("status", ms, 23))
        if media_bytes and ms >= start and (ms - start) % 150 == 0:
            q.add(Item("preview", ms, media_bytes))
        packet = q.transmit(ms, next_command)
        if packet:
            packet_count += 1
            extra = (
                370 if fault == "late" and disturbed and packet.kind == "command" else 0
            )
            heapq.heappush(
                inflight, (q.busy + propagation() + extra, packet_count, packet)
            )
        while inflight and inflight[0][0] <= ms:
            _, _, item = heapq.heappop(inflight)
            if not link:
                upstream_drops += 1
            elif item.kind == "command":
                wait.append(item)
            elif item.kind == "status":
                statuses.append(ms - item.stamp)
            elif item.kind == "preview":
                assembled[item.stamp] = assembled.get(item.stamp, 0) + (
                    item.payload or item.size
                )
                if assembled[item.stamp] == media_bytes:
                    pictures.append(ms - item.stamp)
        if scheduled:
            for item in wait:
                status = gate.receive(ms, item.data)
                delay.append(ms - item.stamp)
                if status == "stop":
                    stop_seen = ms if stop_seen is None else stop_seen
                if detail:
                    trace.append(
                        dict(
                            ms=ms, event="received", generated=item.stamp, status=status
                        )
                    )
            wait.clear()
            if ms % 20 == 0:
                cov = (
                    None
                    if fault == "coverage" and disturbed
                    else Coverage(Stamp(1, ms - 1, 1), 2.0, 2.0, 2.0, 0.25, 0.0)
                )
                gate.decide(ms, "radio", cov, permit=True, link=link)
        # Independent expiry is sampled even during a host scheduling stall.
        report = gate.sink.read(ms)
        if previous != report.reason:
            transitions.append([ms, report.reason])
            previous = report.reason
        if report.eligible:
            generated = issued[report.sequence]
            command_age = max(command_age, ms - generated)
            if ms >= generated + 149 or ms >= report.expires:
                stale_applied += 1
            if fault != "none" and ms >= resume:
                obsolete += 1
            used += 1
            if first is None:
                first = ms
            last = ms
        elif first is not None and not held:
            held.append(ms)

    def quantile(times, p):
        return sorted(times)[math.ceil(p * len(times)) - 1] if times else None

    active = first is not None and first < fault_at
    return dict(
        scope="virtual-serial",
        policy=policy,
        seed=seed,
        fault=fault,
        aligned=align,
        bps=budget.bps,
        cadence_ms=budget.cadence_ms,
        source_media_bytes=media_bytes,
        ack_received_ms=ack_rx,
        start_ms=start,
        first_ms=first,
        last_ms=last,
        eligible_ms=used,
        continued=bool(last == total - 1),
        status_count=len(statuses),
        status_p95_ms=quantile(statuses, 0.95),
        preview_count=len(pictures),
        preview_max_ms=max(pictures, default=None),
        fault_ms=fault_at if fault != "none" else None,
        stop_seen_ms=stop_seen,
        first_hold_ms=held[0] if held else None,
        command_count=len(delay),
        command_p95_ms=quantile(delay, 0.95),
        command_max_ms=max(delay, default=None),
        maximum_applied_age_ms=command_age,
        entered=active,
        queue_peak=q.peak,
        replaced=q.replaced,
        dropped_in_transit=upstream_drops,
        bytes_started=q.bytes,
        previews_scheduled=q.media_completed,
        stale_eligible_ms=stale_applied,
        unrequested_resume_ms=obsolete,
        transitions=transitions,
        **(dict(trace=trace) if detail else {}),
    )


# Illustrative independent budgets for a small diagnostic record. Real payload
# sizing needs measured goodput and confirmation that the content is usable.
ADMITTED = {"fast": 384, "medium": 64, "narrow": 0}


def compare(seed=813, fault="none", *, detail=False):
    rows = {}
    for name, budget in BUDGETS.items():
        rows[name] = {}
        for label, policy, size in (
            ("fifo", "fifo", 720),
            ("reserved", "reserve", 720),
            ("limited", "reserve", ADMITTED[name]),
            ("aligned", "reserve", ADMITTED[name]),
        ):
            rows[name][label] = rehearse(
                seed,
                fault,
                budget=budget,
                policy=policy,
                detail=detail,
                media_bytes=size,
                align=label == "aligned",
            )
    summary = {
        label: {
            test: {
                k: r[k]
                for k in (
                    "eligible_ms",
                    "continued",
                    "command_p95_ms",
                    "preview_count",
                    "maximum_applied_age_ms",
                    "stale_eligible_ms",
                    "unrequested_resume_ms",
                )
            }
            for test, r in results.items()
        }
        for label, results in rows.items()
    }
    return dict(
        scope="synthetic-8n1",
        seed=seed,
        fault=fault,
        profiles=summary,
        **(dict(trace=rows) if detail else {}),
    )
