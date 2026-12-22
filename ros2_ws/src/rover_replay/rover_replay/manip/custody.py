"""Offline custody ledger for a single assigned transfer.

This tracks evidence from a fixture. It never commands an actuator or infers
possession from a request, elapsed time, a detector score or integrated motion.
"""

from __future__ import annotations
from dataclasses import asdict, dataclass

from ..clock import Stamp
from ..records import canonical, digest, finite, identifier, natural


@dataclass(frozen=True, slots=True)
class Assignment:
    reference: str
    revision: int
    item: str
    source: str
    destination: str
    grip: str
    mass_kg: float
    stage: int = 1

    def __post_init__(self):
        for name in (
            self.reference,
            self.item,
            self.source,
            self.destination,
            self.grip,
        ):
            identifier(name)
        natural(self.stage, 1, 2)
        natural(self.revision, 1)
        if (
            self.source == self.destination
            or not finite(self.mass_kg)
            or self.mass_kg <= 0
        ):
            raise ValueError("assignment")

    @property
    def fingerprint(self):
        return digest(canonical(asdict(self)))


@dataclass(frozen=True, slots=True)
class Load:
    """One synchronized observation. 'station' is a visible sign or None."""

    stamp: Stamp
    sequence: int
    assignment: str
    item: str
    station: str | None
    class_seen: str
    video: bool
    stationary_base: bool
    referenced: bool
    route_clear: bool
    left: bool
    right: bool
    open: bool
    bottom_m: float
    drift_m: float
    speed_m_s: float
    load_n: float
    miss_m: float | None
    tip_clear: bool
    stopped: bool = False

    def valid(self, now, epoch, order, previous, previous_ms):
        if (
            self.stamp.age(now, epoch) >= 60
            or natural(self.sequence, 1) <= previous
            or self.stamp.ms <= previous_ms
        ):
            raise ValueError("old_observation")
        if self.assignment != order.fingerprint:
            raise ValueError("assignment_changed")
        if self.item != order.item or self.class_seen != order.grip:
            raise ValueError("wrong_item")
        if self.station is not None:
            identifier(self.station)
        flags = (
            self.video,
            self.stationary_base,
            self.referenced,
            self.route_clear,
            self.left,
            self.right,
            self.open,
            self.tip_clear,
            self.stopped,
        )
        if (
            not all(type(x) is bool for x in flags)
            or self.stopped
            or not self.video
            or not self.referenced
            or not self.route_clear
        ):
            raise ValueError("support_lost")
        if (
            not finite(self.bottom_m, self.drift_m, self.speed_m_s, self.load_n)
            or self.drift_m < 0
            or self.speed_m_s < 0
            or self.load_n < 0
            or self.bottom_m < -0.002
            or self.miss_m is not None
            and (not finite(self.miss_m) or self.miss_m < 0)
            or self.open
            and (self.left or self.right)
        ):
            raise ValueError("invalid_load_evidence")


class Transfer:
    """One immutable order. A fault latches uncertainty until a separate review."""

    phases = {
        "source": {"identify"},
        "grasp": {"approach", "close"},
        "lift": {"raising", "lift"},
        "retain": {"retain"},
        "ready": {"retain", "depart"},
        "carrying": {"travel", "arrive"},
        "placing": {"lowering", "lower"},
        "supported": {"opening", "release"},
        "clear": {"verify"},
    }

    def __init__(self, order: Assignment, epoch: int, *, capacity_kg: float, grip: str):
        if (
            not isinstance(order, Assignment)
            or not finite(capacity_kg)
            or order.mass_kg > capacity_kg
            or order.grip != identifier(grip)
        ):
            raise ValueError("unrated_fixture")
        self._order = order
        self.epoch = natural(epoch, 1)
        self.phase = "source"
        self.reason = ""
        self.possession = "empty"
        self._last = -1
        self._sample = -1
        self._seq = 0
        self._stable_since = None
        self._count = 0
        self._log = []

    @property
    def order(self):
        return self._order

    @property
    def terminal(self):
        return self.phase in ("held", "verified")

    def _change(self, state):
        self.phase = state
        self._stable_since = None
        self._count = 0

    def _stable(self, ms, span=160):
        if self._stable_since is None:
            self._stable_since = ms
        self._count += 1
        return self._count >= 4 and ms - self._stable_since >= span

    def stop(self, why):
        if not self.terminal:
            if self.phase != "source":
                self.possession = "unknown"
            self._change("held")
            self.reason = identifier(why)

    def tick(self, ms):
        if self.terminal:
            return self.phase
        if type(ms) is not int or ms < 0 or ms < self._last:
            self.stop("clock")
        elif self._sample != -1 and ms - self._sample >= 100:
            self.stop("load_timeout")
        else:
            self._last = ms
        return self.phase

    def apply(self, ms: int, action: str, x: Load):
        if self.terminal:
            return self.phase
        if self.tick(ms) == "held":
            return self.phase
        before = self.phase
        try:
            if not isinstance(action, str) or action not in self.phases[before]:
                raise ValueError("order")
            if not isinstance(x, Load) or not isinstance(x.stamp, Stamp):
                raise ValueError("missing_load")
            x.valid(ms, self.epoch, self.order, self._seq, self._sample)
            self._seq = x.sequence
            self._sample = x.stamp.ms
            self._transition(action, x)
        except (ValueError, TypeError, AttributeError) as exc:
            cause = str(exc)
            if not cause.isidentifier() or not cause.isascii() or len(cause) > 60:
                cause = "invalid_observation"
            self.stop(cause)
        event = dict(
            ms=ms,
            action=action if isinstance(action, str) else None,
            before=before,
            after=self.phase,
            possession=self.possession,
            reason=self.reason,
        )
        try:
            event["observation_sha256"] = digest(canonical(asdict(x)))
        except (ValueError, TypeError):
            event["observation_sha256"] = None
        self._log.append(event)
        return self.phase

    def _transition(self, action, x):
        if action != "travel" and not x.stationary_base:
            raise ValueError("base_not_held")
        if (
            action
            in ("identify", "approach", "close", "raising", "lift", "retain", "depart")
            and x.station != self.order.source
        ):
            raise ValueError("source_sign")
        if (
            action in ("arrive", "lowering", "lower", "opening", "release", "verify")
            and x.station != self.order.destination
        ):
            raise ValueError("destination_sign")
        if action in ("lowering", "lower", "opening", "release", "verify") and (
            x.miss_m is None or x.miss_m > 0.045
        ):
            raise ValueError("missed_zone")
        bilateral = x.left and x.right and not x.open and x.drift_m <= 0.008
        clear = x.bottom_m >= 0.040
        weight = 9.81 * self.order.mass_kg
        supported = (
            x.bottom_m <= 0.002 and x.speed_m_s < 0.008 and x.load_n < 0.20 * weight
        )
        if (
            action
            in (
                "close",
                "raising",
                "lift",
                "retain",
                "depart",
                "travel",
                "arrive",
                "lowering",
                "lower",
            )
            and not bilateral
        ):
            raise ValueError("lost_grip")
        if action in ("lift", "retain", "depart", "travel", "arrive"):
            if not clear or not 0.65 * weight <= x.load_n <= 1.35 * weight:
                raise ValueError("unconfirmed_load")
        if (
            action in ("raising", "lowering")
            and x.bottom_m > 0.003
            and not 0.50 * weight <= x.load_n <= 1.50 * weight
        ):
            raise ValueError("partial_load")
        if action == "approach" and x.bottom_m > 0.002:
            raise ValueError("item_moved")
        if action == "opening" and not supported:
            raise ValueError("no_support")
        if action == "identify":
            if not x.open or not supported or not x.tip_clear:
                raise ValueError("blocked_pickup")
            self._change("grasp")
        elif action == "close":
            if x.bottom_m > 0.002:
                raise ValueError("premature_lift")
            self.possession = "unverified"
            self._change("lift")
        elif action == "lift":
            self._change("retain")
        elif action == "retain":
            if self.phase == "retain" and self._stable(x.stamp.ms):
                self.possession = "retained"
                self._change("ready")
        elif action == "depart":
            self._change("carrying")
        elif action == "arrive":
            self._change("placing")
        elif action == "lower":
            if not supported:
                raise ValueError("no_support")
            self._change("supported")
        elif action in ("release", "verify"):
            if not supported or not x.open or not x.tip_clear:
                raise ValueError("release_unconfirmed")
            if action == "release":
                self.possession = "checking"
                self._change("clear")
            elif self._stable(x.stamp.ms):
                self.possession = "empty"
                self._change("verified")

    def receipt(self):
        return dict(
            order=asdict(self.order),
            order_sha256=self.order.fingerprint,
            phase=self.phase,
            reason=self.reason,
            possession=self.possession,
            epoch=self.epoch,
            events=[e.copy() for e in self._log],
        )


class DeliveryBook:
    """Keep original assignments even if an operator later requests a change."""

    def __init__(self, orders):
        self.orders = tuple(orders)
        if (
            not self.orders
            or not all(isinstance(x, Assignment) for x in self.orders)
            or not any(x.stage == 1 for x in self.orders)
        ):
            raise ValueError("no_first_stage")
        if len({x.reference for x in self.orders}) != len(self.orders) or len(
            {x.item for x in self.orders}
        ) != len(self.orders):
            raise ValueError("duplicate_order")
        self.runs = {}

    def begin(self, reference, epoch, *, capacity_kg, grip):
        order = next((x for x in self.orders if x.reference == reference), None)
        if order is None or reference in self.runs:
            raise ValueError("unassigned_or_duplicate")
        if any(r.phase != "verified" for r in self.runs.values()):
            raise ValueError("open_custody")
        if order.stage == 2 and any(
            o.reference not in self.runs for o in self.orders if o.stage == 1
        ):
            raise ValueError("pending_first_stage")
        self.runs[reference] = Transfer(
            order, epoch, capacity_kg=capacity_kg, grip=grip
        )
        return self.runs[reference]

    def receipt(self):
        return [
            self.runs[x.reference].receipt()
            if x.reference in self.runs
            else dict(order=asdict(x), phase="pending")
            for x in self.orders
        ]
