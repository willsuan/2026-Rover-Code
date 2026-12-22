"""Two-stage operator recall for disconnected post exercises.

A recalled attempt is canceled. A fresh, matching confirmation after measured
rest may start a separate task with its own generation, goal and deadline.
This profile requires a continuously available command link throughout.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math

from .breadcrumb import Breadcrumbs, Follower
from .chassis import Chassis
from .clock import Stamp
from .executive import Phase, Proof
from .geometry import Pose
from .guard import held
from .records import finite, identifier, natural
from .route_policy import RoutePolicy


@dataclass(frozen=True, slots=True)
class Order:
    action: str
    run_id: str
    task: str
    generation: int
    stamp: Stamp
    request: int
    metres: float | None

    def __post_init__(self):
        identifier(self.run_id)
        identifier(self.task)
        natural(self.generation, 1)
        natural(self.request, 1)
        if (
            self.action not in ("recall", "confirm")
            or type(self.stamp) is not Stamp
            or (
                self.metres is not None
                and (not finite(self.metres) or not 0.40 <= self.metres <= 100)
            )
        ):
            raise ValueError("recall_order")


class RecallPolicy(RoutePolicy):
    def __init__(self, *args, **kwargs):
        if kwargs.get("segment") is not None:
            raise ValueError("requires_command_link")
        super().__init__(*args, **kwargs)
        self.crumbs = Breadcrumbs()
        self.follower = None
        self.pending = None
        self.rest_ms = None
        self.released_ms = None
        self.denied = ""
        self._instruction = None
        self._last_fix_ms = -1
        self._valid_fixes = 0

    def deliver(self, order):
        if type(order) is not Order or self._instruction is not None:
            raise ValueError("single_order_required")
        self._instruction = order

    def _deny(self, ms, why):
        self.pending = None
        self.gate.revoke(why)
        if not self.denied:
            self.denied = why
            self.journal.emit(ms, "recall", "declined", dict(reason=why))
        if self.outcome is None:
            return self._abort(ms, why)
        return held(why)

    def _validate(self, ms, order):
        if (
            order.run_id != self.journal.run.run_id
            or order.task != self.task_id
            or order.generation != self.generation
            or order.stamp.age(ms, self.epoch) >= 150
            or order.stamp.ms + order.stamp.error_ms > ms
        ):
            raise ValueError("recall_binding")
        lo = order.stamp.ms - order.stamp.error_ms
        if lo <= self._contract.opened:
            raise ValueError("recall_binding")
        if order.action == "recall":
            if self.pending or self.outcome or self.phase == "aborting" or self.denied:
                raise ValueError("recall_state")
        elif (
            not self.pending
            or self.rest_ms is None
            or lo <= self.rest_ms
            or self.outcome != Phase.CANCELED
            or order.request != self.pending.request
            or order.metres != self.pending.metres
        ):
            raise ValueError("recall_confirmation")

    def _grant(self, ms, order):
        route = self.crumbs.close(order.metres)
        closes = min(self.spec.deadline_ms, ms + 65000)
        if closes - ms < 1500:
            raise ValueError("recall_deadline")
        self.task_id = f"retrace-{self.spec.marker_id}"
        self.generation = self.executive.start(
            ms, self.task_id, "retrace", closes - ms, origin="fixture"
        )
        self._contract = replace(
            self._contract,
            session=self._contract.session + 1,
            generation=self.generation,
            opened=ms,
            closes=closes,
        )
        self.gate.authorize(ms, self._contract, self.task_id)
        self.follower = Follower(route, ms)
        self.released_ms = ms
        self.reason = ""
        self.pending = None
        self.outcome = None
        self._rest = 0
        self._seq = 1
        self._send_by = ms + 40
        self._previous = (0, 0)
        self.last_intent = None
        self.sighting = None
        self._last_ms = ms
        self._transition(ms, "retrace")
        self.journal.emit(
            ms,
            "recall",
            "grant",
            dict(
                task=self.task_id,
                generation=self.generation,
                count=len(route.points),
                endpoint=route.points[-1],
                length=route.length,
                closes=closes,
            ),
        )
        return held("await_ack")

    def step(self, ms, data):
        order, self._instruction = self._instruction, None
        if order is not None:
            self.journal.emit(ms, "recall", "order", asdict(order))
        if self.follower is not None:
            if order is not None and self.outcome is None:
                return self._deny(ms, "unexpected_order")
            return super().step(ms, data)
        if order is None and self.pending is None:
            report = super().step(ms, data)
            if self.outcome is None and self.phase != "aborting":
                try:
                    self.crumbs.add(ms, self.odom.global_pose)
                except ValueError:
                    return self._deny(ms, "trail_discontinuity")
            return report
        try:
            if order is not None:
                self._validate(ms, order)
                if order.action == "recall":
                    self.pending = order
                    self.requested_ms = ms
            if data.external_stop:
                self.executive.stop(ms)
                return self._deny(ms, "global_stop")
            if data.cancel or data.link is not True or data.status is not None:
                return self._deny(ms, "recall_interlock")
            if (
                ms - self.requested_ms >= 3000
                or ms - self.odom.ms != self.profile.period_ms
            ):
                return self._deny(ms, "recall_timeout")
            # Cancel before reading the next motion sample. No old request
            # may be applied while waiting for a new permit.
            report = super().step(ms, replace(data, cancel=True))
            self._sense(ms, data)
            self.crumbs.add(ms, self.odom.global_pose)
            if self.outcome is not None:
                if self.outcome != Phase.CANCELED:
                    return self._deny(ms, "recall_outcome")
                if self.rest_ms is None:
                    self.rest_ms = ms
                elif not self._rest_sample(ms, data.motion):
                    return self._deny(ms, "rest_lost")
            if order is not None and order.action == "confirm":
                return self._grant(ms, order)
            return report
        except ValueError as exc:
            reason = str(exc)
            if not reason.replace("_", "").isalnum() or len(reason) > 60:
                reason = "recall_input"
            return self._deny(ms, reason)

    def _propose(self, ms, data, speed, turn):
        if self.follower is None:
            return super()._propose(ms, data, speed, turn)
        if self.phase == "settle":
            return None
        cov = self.odom.covariance
        sigma = math.sqrt(cov[0, 0] + cov[1, 1])
        before = self.follower.passed
        proposal = self.follower.update(
            ms, self.odom.global_pose, sigma, speed=speed, turn=turn
        )
        if self.follower.passed > before:
            self.journal.emit(
                ms,
                "recall",
                "turn_rest",
                dict(index=self.follower.passed, arc=self.follower.arc),
            )
        if proposal.state == "settle":
            self._transition(ms, "settle")
            self.executive.verify(ms, self.task_id)
            self.gate.revoke("settle")
            self._rest = 0
        return proposal

    def _settle(self, ms, data):
        if self.follower is None:
            return super()._settle(ms, data)
        if ms - self._phase_ms >= 3000:
            return self._abort(ms, "return_evidence")
        if ms == self._phase_ms:
            return held("settle")
        if not self._rest_sample(ms, data.motion):
            self._valid_fixes = 0
            return held("settle")
        fix = data.fix
        if fix is None or fix.stamp.ms <= self._phase_ms:
            return held("settle")
        if (
            fix.stamp.ms <= self._last_fix_ms
            or fix.stamp.age(ms, self.epoch) >= 100
            or fix.datum != self.odom.datum
            or not finite(fix.east, fix.north, fix.heading, fix.sigma_m, fix.sigma_rad)
            or not 0.005 <= fix.sigma_m <= 0.05
            or not 0.001 <= fix.sigma_rad <= 0.04
        ):
            return self._abort(ms, "return_fix")
        self._last_fix_ms = fix.stamp.ms
        # Cross-check raw antenna measurements directly. They share the GNSS
        # source with localization and are not independent ground truth.
        a, b = self.odom.antenna
        reference = Pose(*self.follower.route.points[-1], fix.heading).point(a, b)
        if math.dist(reference, (fix.east, fix.north)) + 3 * fix.sigma_m > 0.34:
            return self._abort(ms, "return_fix")
        self._valid_fixes += 1
        if self._valid_fixes < 3:
            return held("settle")
        self.outcome = self.executive.acknowledge(
            ms,
            self.task_id,
            Proof(
                self.task_id,
                self.generation,
                Stamp(self.epoch, ms),
                "rest",
                f"rest-{ms}",
                True,
            ),
            Proof(
                self.task_id,
                self.generation,
                fix.stamp,
                "waypoint",
                f"fix-{fix.stamp.ms}",
                True,
            ),
        )
        self._transition(ms, "returned")
        return held("returned")


class RecallChassis(Chassis):
    def update(self, ms, data, suspended=False, injection=None, *, order=None):
        policy = self.policy
        before = policy.generation
        if order is not None:
            if suspended:
                raise ValueError("no_delivery_during_suspension")
            policy.deliver(order)
        result = super().update(ms, data, suspended, injection)
        if policy.generation != before:
            if (
                self.interlocked
                or self.bus.fault
                or not order
                or order.action != "confirm"
                or policy.released_ms != ms
                or policy.generation != before + 1
                or result[0].eligible
                or any(result[1:])
            ):
                raise ValueError("invalid_return_handoff")
            self.bus.arm(ms, "base", policy.generation)
            self._opened = ms
        return result
