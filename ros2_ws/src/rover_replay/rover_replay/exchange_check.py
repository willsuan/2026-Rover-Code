"""Cross-check typed bag records against the sealed event stream.

The same predicates work on independent native ROS objects and on the
standalone decoder. They only apply to the virtual post fixture.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import math

from .drive import WHEELS
from .exchange import TOPICS, PREFIX, NS, UNKNOWN
from .records import Journal, digest, parse


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def millis(stamp):
    require(
        stamp.sec >= 0
        and 0 <= stamp.nanosec < 1_000_000_000
        and not stamp.nanosec % NS,
        "time format",
    )
    return stamp.sec * 1000 + stamp.nanosec // NS


class Audit:
    def __init__(self, profile, journal):
        self.run = Journal.check(journal, profile).run
        self.profile = profile
        self.sha = digest(journal)
        self.events = defaultdict(list)
        self.total = 0
        for line in journal.splitlines()[1:-1]:
            row = parse(line)
            self.events[row["ms"]].append(row)
            self.total += row["source"] == "model"
        self.first = self.events[0][0]
        self.task = self.first["data"]["task"]
        self.group = defaultdict(list)
        self.counts = Counter()
        self.ticks = 0
        self.intent = None
        self.rest = False
        self.clearance = ""
        self.evidence = []
        self.terminal = ""
        self.eligible = 0
        self.feedback = []
        self.phase = ""
        self.track = ""
        self.coverage_ms = None

    def accept(self, topic, typename, timestamp, msg):
        name = topic.removeprefix(PREFIX)
        require(
            topic.startswith(PREFIX) and name in TOPICS and TOPICS[name] == typename,
            "unknown channel",
        )
        if self.group and timestamp != (self.ticks * self.profile.period_ms * NS):
            self._tick()
        require(timestamp == self.ticks * self.profile.period_ms * NS, "cadence")
        if name not in ("local", "global"):
            require(
                (msg.run_id, msg.clock_epoch) == (self.run.run_id, self.run.epoch),
                "run binding",
            )
            require(getattr(msg, "task_id", self.task) == self.task, "task binding")
        self.counts[name] += 1
        self.group[name].append(msg)
        require(
            len(self.group[name]) <= ({"feedback": 11, "evidence": 2}.get(name, 1)),
            "duplicate message",
        )

    def _tick(self):
        seq = self.ticks + 1
        now = self.ticks * self.profile.period_ms
        g = self.group
        events = self.events[now]
        model = [e for e in events if e["source"] == "model"]
        require(
            len(model) == len(g["mission"]) == len(g["decision"]) == 1,
            "incomplete decision",
        )
        event = model[0]
        data = event["data"]
        for e in events:
            if e["source"] == "executive":
                self.executive = e
                if e["kind"] in ("verified", "aborted", "canceled"):
                    self.terminal = e["kind"]
        task = self.executive["data"]
        if g["intent"]:
            i = g["intent"][0]
            expected = 2 if self.intent is None else self.intent.sequence + 1
            require(
                not self.terminal
                and i.sequence == expected
                and i.source_id == "fixture-nav"
                and i.source_kind == 2
                and i.permit_generation == task["generation"]
                and millis(i.header.stamp) == now
                and millis(i.ttl) == self.profile.intent_ms
                and i.header.frame_id == "base_link"
                and math.isfinite(i.forward_mps)
                and math.isfinite(i.yaw_rate_radps),
                "intent",
            )
            self.intent = i
        d = g["decision"][0]
        reasons = [data["decision"]] + (["sink_only"] if data["suspended"] else [])
        require(
            d.decision_sequence == seq
            and millis(d.header.stamp) == now
            and d.header.frame_id == "base_link"
            and list(d.reasons) == reasons
            and list(d.evidence_ids) == [event["id"]]
            and d.permit_generation == task["generation"]
            and not d.feedback_confirmed
            and d.source_sequence == data["seq"],
            "decision binding",
        )
        if data["decision"] == "eligible":
            i = self.intent
            if not data["suspended"]:
                self.coverage_ms = data["scan_ms"]
            require(
                i is not None
                and d.state == 2
                and not self.terminal
                and self.coverage_ms is not None
                and d.selected_source == i.source_id
                and d.source_sequence == i.sequence
                and 0
                <= d.source_age_upper_ms
                == now - millis(i.header.stamp)
                < millis(i.ttl)
                and 0
                <= now - self.coverage_ms
                <= d.coverage_age_upper_ms
                < self.profile.coverage_ms
                and d.coverage_age_upper_ms - (now - self.coverage_ms)
                <= self.profile.sync_error_ms
                and now < data["expires"] <= millis(i.header.stamp) + millis(i.ttl)
                and [i.forward_mps, i.yaw_rate_radps]
                == [v * 0.001 for v in data["requested"]],
                "expired or inconsistent decision",
            )
            self.eligible += 1
        else:
            state = 1 if data["phase"] in ("settle", "arrived", "held") else 0
            require(
                d.state == state
                and not d.selected_source
                and not d.source_sequence
                and d.source_age_upper_ms == d.coverage_age_upper_ms == UNKNOWN
                and not any(data["requested"] + data["applied"]),
                "uncontrolled hold",
            )
        self._feedback(g["feedback"], data, now, seq)
        camera = [e["data"] for e in events if e["source"] == "camera"]
        require(len(camera) == len(g["observation"]), "camera accounting")
        if camera:
            c = camera[0]
            o = g["observation"][0]
            require(
                o.sequence == c["sequence"]
                and o.role == "post"
                and o.reason == c["reason"]
                and o.observation_id == f"{self.run.run_id}/camera/{o.sequence}"
                and o.header.frame_id == "odom"
                and millis(o.ttl) == self.profile.observation_ms,
                "observation",
            )
            if c["xy"] is not None:
                p = o.estimate.pose.position
                require(
                    o.quality == 2
                    and [p.x, p.y] == c["xy"]
                    and o.calibration_id == "fixture-v1"
                    and o.track_id == self.task
                    and o.pair_skew_ns <= 10 * NS
                    and o.clock_uncertainty_ns <= self.profile.sync_error_ms * NS
                    and 0
                    <= c["capture"] - millis(o.header.stamp)
                    <= o.pair_skew_ns / NS
                    and millis(o.header.stamp) <= now
                    and (now - millis(o.header.stamp)) * NS + o.clock_uncertainty_ns
                    < millis(o.ttl) * NS
                    and all(0 < o.estimate.covariance[j] <= 0.045**2 for j in (0, 7)),
                    "invalid metric observation",
                )
                self.track = o.observation_id
            else:
                require(o.quality == 0 and not o.track_id, "false observation")
                self.track = ""
        require(len(g["local"]) == len(g["global"]), "pose pairing")
        for name, frame in (("local", "odom"), ("global", "map")):
            for p in g[name]:
                q = p.pose.orientation
                require(
                    millis(p.header.stamp) == now
                    and p.header.frame_id == frame
                    and math.isfinite(p.pose.position.x)
                    and math.isfinite(p.pose.position.y)
                    and abs(math.hypot(q.z, q.w) - 1) < 1e-9,
                    "pose",
                )
        witnesses = {e["id"]: e for e in events if e["source"] == "witness"}
        require(len(witnesses) == len(g["evidence"]), "missing witness")
        for w in sorted(g["evidence"], key=lambda w: w.kind != "rest"):
            e = witnesses.pop(w.event_id, None)
            require(
                e
                and e["kind"] == w.kind
                and w.verified
                and w.profile_id == self.profile.sha256
                and w.artifact_key == "journal.jsonl"
                and w.sha256 == self.sha
                and w.calibration_set == "fixture-v1"
                and list(w.source_ids) == [e["data"]["sample"]]
                and millis(w.header.stamp) == e["data"]["captured"],
                "witness binding",
            )
            self.evidence.append(w.event_id)
            if w.kind == "rest":
                self.rest = True
            if w.kind == "clearance":
                self.clearance = w.event_id
        m = g["mission"][0]
        require(
            m.revision == seq
            and m.control_mode == "offline"
            and m.mission == "synthetic_post"
            and millis(m.header.stamp) == now
            and m.step == data["phase"]
            and list(m.held_resources) == task["resources"]
            and m.stopped_observed == self.rest
            and m.arrival_verified
            == bool(self.clearance)
            == (self.terminal == "verified")
            and m.arrival_evidence_id == self.clearance
            and (not self.clearance or self.rest),
            "mission state",
        )
        if self.phase != m.step:
            self.feedback.append(
                dict(
                    ms=now,
                    fields=dict(
                        step=m.step,
                        target_observation_id=self.track
                        if m.step in ("approach", "settle")
                        else "",
                        held_resources=list(m.held_resources),
                        blocking_reason=reasons[0]
                        if m.step in ("aborting", "held")
                        else "",
                    ),
                )
            )
            self.phase = m.step
        g.clear()
        self.ticks += 1

    def _feedback(self, rows, data, now, seq):
        expected = {
            ("gate", "forward"): (1, "m/s", data["requested"][0] * 0.001, 0.0),
            ("gate", "yaw_rate"): (1, "rad/s", data["requested"][1] * 0.001, 0.0),
            ("mock-left", "rim_speed"): (2, "m/s", data["applied"][0], 0.0),
            ("mock-right", "rim_speed"): (2, "m/s", data["applied"][1], 0.0),
        }
        if len(rows) > 4:
            expected.update(
                {(k, "rotation"): (4, "rad/s", None, 0.005) for k in WHEELS}
            )
            expected[("gyro", "yaw_rate")] = (4, "rad/s", None, 0.0015)
        for f in rows:
            key = f.device_id, f.quantity
            require(key in expected, "feedback device")
            kind, unit, value, sigma = expected.pop(key)
            require(
                f.provenance == kind
                and f.unit == unit
                and f.sequence == seq
                and millis(f.header.stamp) == now
                and f.calibration_id == "fixture-v1"
                and f.standard_uncertainty == sigma
                and math.isfinite(f.value)
                and (value is None or (f.valid and value == f.value))
                and (f.valid or f.value == 0.0),
                "feedback binding",
            )
        require(not expected, "missing feedback")

    def finish(self, action):
        if self.group:
            self._tick()
        require(self.total == self.ticks > 0, "truncated exchange")
        goal = action["goal"]
        require(
            action["action"] == "ExecuteTask"
            and goal["task_id"] == self.task
            and goal["skill"] == "post"
            and goal["clock_epoch"] == self.run.epoch
            and goal["profile_id"] == self.profile.sha256
            and goal["run_id"] == self.run.run_id
            and goal["trigger_event_id"] == self.first["id"]
            and goal["target_role"] == "post"
            and action["feedback"] == self.feedback,
            "action transcript",
        )
        outcome = {"verified": 1, "aborted": 2, "canceled": 3}.get(self.terminal)
        result = action["result"]
        require(
            (outcome is None and result is None)
            or (
                outcome is not None
                and result
                and result["outcome"] == outcome
                and result["evidence_ids"] == self.evidence
                and result["reason"]
                == (self.executive["data"]["reason"] or self.terminal)
            ),
            "action outcome",
        )
        return dict(
            ticks=self.ticks,
            eligible=self.eligible,
            counts=dict(self.counts),
            outcome=self.terminal or "unconfirmed_hold",
        )
