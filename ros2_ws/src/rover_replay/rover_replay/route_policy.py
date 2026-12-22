"""Feedback controller for a disconnected post mission.

Its inputs are a prior map, a bounded goal hint and timed virtual sensors.
No world, ground truth poses, contact labels or scoring callbacks are inputs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict

from .camera import RGBD, Rig
from .clock import Stamp
from .drive import Geometry, wheel_sides
from .executive import Executive, Phase, Proof
from .geometry import Footprint, Pose
from .guard import Gate, Report, held
from .localization import Fix, Motion, Localizer
from .navigation import Graph, Navigator, Proposal
from .planning import Terrain
from .post_lock import LocalPost, PostLock, approach, in_band
from .ranging import Scan, coverage, range_witness
from .records import Journal, Profile, finite
from .wire import Contract, Frame, Kind, Source
from .supervision import Segment, Status, Supervision


@dataclass(frozen=True, slots=True)
class TaskSpec:
    marker_id: int
    hint: tuple[float, float]
    final_yaw: float
    deadline_ms: int = 90000


@dataclass(frozen=True, slots=True)
class Inputs:
    motion: Motion | None
    fix: Fix | None
    scan: Scan
    image: RGBD | None
    graph: Graph
    link: bool = True
    cancel: bool = False
    external_stop: bool = False
    status: Status | None = None


class RoutePolicy:
    def __init__(
        self,
        profile: Profile,
        journal: Journal,
        grid: Terrain,
        graph: Graph,
        initial: Pose,
        spec: TaskSpec,
        *,
        slope_weight: float = 1.0,
        mapping: bool = False,
        detour_weight: float = 10.0,
        segment: Segment | None = None,
    ):
        run = journal.run
        self.journal = journal
        self.profile = profile
        self.geom = Geometry()
        self.body = Footprint()
        self.spec = spec
        self.epoch = run.epoch
        self.task_id = f"post-{spec.marker_id}"
        self.odom = Localizer(initial, self.epoch, "local-enu-v1")
        self.nav = Navigator(grid)
        if type(mapping) is not bool:
            raise ValueError("map_mode")
        if not finite(detour_weight) or not 0 <= detour_weight <= 50:
            raise ValueError("detour_weight")
        self.detour_weight = detour_weight
        self.scan_map = None
        self.revisions = []
        if mapping:
            from .scan_map import ScanMap

            self.scan_map = ScanMap(grid, profile, self.epoch)
        self.lock = PostLock(profile, Rig(), spec.marker_id, self.epoch)
        self.gate = Gate(profile, self.epoch)
        self.executive = Executive(journal)
        self.generation = self.executive.start(
            0, self.task_id, "post", spec.deadline_ms, origin="fixture"
        )
        self.phase = "stage"
        self.reason = ""
        self._phase_ms = 0
        self._rest = 0
        self._seq = 1
        self._send_by = 40
        self._previous = (0, 0)
        # Read-only inspection of the original proposal and the per-image result.
        self.last_intent: Frame | None = None
        self.sighting: tuple[LocalPost | None, str] | None = None
        self.outcome = None
        self.target_gap = None
        self.rejected_fixes = 0
        self._last_image_seq = 0
        self._last_scan_ms = -1
        self._witness_count = 0
        self._last_ms = -1
        staging = (
            spec.hint[0] - 2.85 * math.cos(spec.final_yaw),
            spec.hint[1] - 2.85 * math.sin(spec.final_yaw),
        )
        self.path = self.nav.start(
            0,
            self.task_id,
            initial,
            staging,
            graph,
            timeout_ms=spec.deadline_ms,
            final_yaw=spec.final_yaw,
            slope_weight=slope_weight,
        )
        self._contract = Contract(
            1 + run.seed,
            1,
            self.generation,
            Source.NAV,
            0,
            spec.deadline_ms,
            0,
            0,
            0,
            spec.deadline_ms,
        )
        self.supervision = None
        self._c2 = None
        if segment is not None:
            self.supervision = Supervision(
                run.run_id, self.epoch, self.task_id, spec.hint, self._contract, segment
            )
            self.journal.emit(0, "supervision", "brief", asdict(segment))
        self.gate.authorize(0, self._contract, self.task_id)

    def _transition(self, ms, phase):
        self.phase = phase
        self._phase_ms = ms
        self.journal.emit(ms, "route", phase, dict(reason=self.reason))

    def _abort(self, ms, reason):
        self.gate.revoke(reason)
        self.nav.cancel(self.task_id)
        if self.phase != "aborting" and self.outcome is None:
            self.reason = reason
            self.executive.cancel(ms, self.task_id, reason)
            self._transition(ms, "aborting")
            self._rest = 0
        return held(reason)

    def _send(self, ms, proposal, scan, link, deadline):
        contract = self._contract
        if ms == 20:
            ack = Frame(
                Kind.ACK,
                contract.session,
                contract.boot,
                self.generation,
                1,
                ms,
                100,
                Source.NAV,
            )
            self.gate.receive(ms, ack.encode())
        request = round(proposal.speed * 1000), round(proposal.yaw_rate * 1000)
        immediate = not any(request) and any(self._previous)
        if ms >= 40 and (ms >= self._send_by or immediate):
            self._seq += 1
            cmd = Frame(
                Kind.DRIVE,
                contract.session,
                contract.boot,
                self.generation,
                self._seq,
                ms,
                self.profile.intent_ms,
                Source.NAV,
                *request,
            )
            self.last_intent = cmd
            self.gate.receive(ms, cmd.encode())
            self._previous = request
            self._send_by = ms + (60 if self._seq % 2 == 0 else 40)
        result = self.gate.decide(
            ms,
            self.task_id,
            scan,
            permit=self.executive.permits(ms, self.task_id, self.generation),
            link=link,
            prerequisite_until=deadline,
        )
        if not result.eligible and ms >= 40:
            return self._abort(ms, result.reason)
        return result

    def _rest_sample(self, ms, motion):
        """Rest is based on sensed wheel and gyro samples after hold."""
        if motion is None or motion.stamp.ms != ms or motion.stamp.epoch != self.epoch:
            self._rest = 0
            return False
        left, right = wheel_sides(motion.rates)
        if max(abs(left), abs(right)) < 0.055 and abs(motion.gyro_radps) < 0.018:
            self._rest += 1
        else:
            self._rest = 0
        return self._rest >= 10

    def _finish(self, ms, verified=False):
        def proof(kind, sample):
            return Proof(
                self.task_id, self.generation, Stamp(self.epoch, ms), kind, sample, True
            )

        self.outcome = self.executive.acknowledge(
            ms,
            self.task_id,
            proof("rest", f"wheels-{ms}"),
            proof("clearance", f"scan-{ms}") if verified else None,
        )
        self._transition(ms, "arrived" if self.outcome == Phase.VERIFIED else "held")
        return held(self.phase)

    def _propose(self, ms, data, speed, turn):
        if self.phase == "stage":
            if self.scan_map is not None:
                stamp = data.scan.stamp
                pose = self.odom.map_odom.compose(self.odom.at(stamp))
                terrain = self.scan_map.consume(ms, data.scan, pose)
                if terrain is not None and self.nav.revise(
                    ms,
                    self.odom.global_pose,
                    terrain,
                    reserve_weight=self.detour_weight,
                ):
                    summary = self.scan_map.summary(ms)
                    path = self.nav.plan
                    self.journal.emit(
                        ms,
                        "mapping",
                        "detour",
                        dict(
                            capture=stamp.ms,
                            remaining_m=path.length_m,
                            index=len(self.revisions) + 1,
                            **summary,
                        ),
                    )
                    self.revisions.append(dict(ms=ms, waypoints=path.points, **summary))
                    # Initiate braking and require a new proposal next cycle.
                    return Proposal(0.0, 0.0, "replanned")
            proposal = self.nav.update(
                ms, self.odom.global_pose, data.graph, self.odom.health(ms)
            )
            if proposal.state == "staged":
                self._transition(ms, "acquire")
            elif self.nav.goal is None:
                raise ValueError(proposal.state)
            return proposal
        if data.image is not None:
            post = self.lock.observe(ms, data.image, self.odom, speed, turn)
            self.sighting = post, self.lock.reason
            if post is not None:
                self._last_image_seq = post.seq
            self.journal.emit(
                ms,
                "camera",
                "post",
                dict(
                    sequence=data.image.seq,
                    capture=data.image.stamp.ms,
                    reason=self.lock.reason,
                    xy=post.xy if post else None,
                    faces=post.faces if post else 0,
                ),
            )
        target = self.lock.target(ms)
        if self.phase == "acquire":
            if ms - self._phase_ms >= 1800:
                raise ValueError("acquisition_timeout")
            if target is None or abs(speed) > 0.025 or abs(turn) > 0.045:
                return Proposal(0.0, 0.0, "acquire")
            xy = self.odom.map_odom.point(*target.xy)
            if math.dist(xy, self.spec.hint) > 0.65:
                raise ValueError("target_mismatch")
            self._transition(ms, "approach")
        if target is None:
            raise ValueError("target_lost")
        proposal, self.target_gap = approach(target, self.odom.local, self.body)
        if self.phase == "approach" and proposal.state == "settle":
            self._transition(ms, "settle")
            self.executive.verify(ms, self.task_id)
            self.gate.revoke("settle")
            self._rest = 0
        return proposal

    def step(self, ms: int, data: Inputs) -> Report:
        self.sighting = None
        if self.outcome is not None:
            return held("terminal")
        if ms <= self._last_ms or ms < 0:
            self.gate.revoke("clock_rewind")
            raise ValueError("new run required")
        self._last_ms = ms
        try:
            if self.phase == "aborting":
                if self._rest_sample(ms, data.motion):
                    return self._finish(ms)
                return held(self.reason)
            if data.external_stop:
                self.executive.stop(ms)
                return self._abort(ms, "global_stop")
            if data.cancel:
                return self._abort(ms, "cancel")
            if data.link is not True:
                return self._abort(ms, "link_loss")
            data.graph.check("local-enu-v1")
            if ms >= self.spec.deadline_ms:
                return self._abort(ms, "deadline")
            if data.motion is None or data.motion.stamp.ms != ms:
                return self._abort(ms, "motion_age")
            if ms > 0:
                self.odom.motion(data.motion)
            if data.fix is not None:
                result = self.odom.fix(data.fix, ms)
                self.rejected_fixes += int(not result.accepted)
                if result.reason in ("datum", "clock"):
                    return self._abort(ms, result.reason)
            health = self.odom.health(ms)
            if health != "ok":
                return self._abort(ms, health)
            speed, _ = self.geom.twist(*wheel_sides(data.motion.rates))
            turn = data.motion.gyro_radps
            if not finite(turn):
                return self._abort(ms, "gyro")
            limit = None
            if self.supervision is not None:
                cov = self.odom.covariance
                sigma = math.sqrt(cov[0, 0] + cov[1, 1])
                limit = self.supervision.observe(
                    ms, data.status, self.odom.global_pose, sigma, self.body
                )
                if self._c2 is not data.status.c2:
                    self._c2 = data.status.c2
                    self.journal.emit(
                        ms,
                        "supervision",
                        "reachability",
                        dict(c2=self._c2, first_loss_ms=self.supervision.entered),
                    )
                if self.supervision.entered is not None and abs(speed) > 0.80:
                    return self._abort(ms, "segment_speed")
            elif data.status is not None:
                return self._abort(ms, "unexpected_status")
            scan = coverage(data.scan, self.body, speed, turn)
            if data.scan.stamp.age(ms, self.epoch) >= self.profile.coverage_ms:
                return self._abort(ms, "coverage_age")
            proposal = self._propose(ms, data, speed, turn)
            if self.phase == "settle":
                if ms - self._phase_ms >= 2400:
                    return self._abort(ms, "rest_timeout")
                if ms == self._phase_ms:
                    return held("settle")
                target = self.lock.target(ms)
                if not target or not in_band(target, self.odom.local, self.body):
                    return self._abort(ms, "arrival_band")
                if (
                    data.scan.stamp.ms > self._last_scan_ms
                    and data.scan.stamp.ms > self._phase_ms
                ):
                    self._last_scan_ms = data.scan.stamp.ms
                    relative = self.odom.local.local(*target.xy)
                    self._witness_count = (
                        self._witness_count + 1
                        if range_witness(data.scan, relative)
                        else 0
                    )
                if self._rest_sample(ms, data.motion) and self._witness_count >= 3:
                    return self._finish(ms, True)
                return held("settle")
            deadline = self.lock.expires if self.phase == "approach" else None
            if limit is not None:
                deadline = min(limit, deadline) if deadline is not None else limit
            return self._send(ms, proposal, scan, data.link, deadline)
        except ValueError as exc:
            # Stable short reasons in the journal, without arbitrary exception text.
            reason = str(exc)
            if not reason.replace("_", "").isalnum() or len(reason) > 60:
                reason = "invalid_sensor"
            return self._abort(ms, reason)
