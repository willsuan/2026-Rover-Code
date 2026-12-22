"""Offline inspection of a verified tape with generated ROS 2 types.

No rclpy, actuator, node, or publication here. Serialized data goes only to a
bag in a private directory. All names are separate from command inputs.
"""

from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .drive import WHEELS
from .records import Journal, Profile, canonical, digest, parse, seal
from .tape import Snapshot, inspect_tape

NS = 1_000_000
UNKNOWN = 2**32 - 1
PREFIX = "/offline/review/"
ROVER = "rover_interfaces/msg/"
TOPICS = {
    "intent": ROVER + "Intent",
    "decision": ROVER + "Decision",
    "feedback": ROVER + "Feedback",
    "observation": ROVER + "Observation",
    "mission": ROVER + "MissionState",
    "evidence": ROVER + "TaskEvidence",
    "local": "geometry_msgs/msg/PoseStamped",
    "global": "geometry_msgs/msg/PoseStamped",
}


def definitions(root=None):
    from rosbags.typesys import Stores, get_typestore, get_types_from_msg

    if root is None:
        root = Path(__file__).resolve().parents[2] / "rover_interfaces" / "msg"
        if not root.is_dir():
            from ament_index_python.packages import get_package_share_directory

            root = Path(get_package_share_directory("rover_interfaces")) / "msg"
    store = get_typestore(Stores.ROS2_HUMBLE)
    for key in sorted(set(TOPICS.values())):
        if key.startswith(ROVER):
            definition = (Path(root) / (key.split("/")[-1] + ".msg")).read_text(
                encoding="utf8"
            )
            store.register(get_types_from_msg(definition, key))
    return store


def time_fields(ms):
    sec, ms = divmod(ms, 1000)
    return dict(sec=sec, nanosec=ms * NS)


def task_records(journal, snapshots, spec, profile):
    """A transcript of the virtual executive, separate from a live action."""
    run = Journal.check(journal, profile).run
    events = [parse(row) for row in journal.splitlines()[1:-1]]
    steps = [e for e in events if e["source"] == "executive"]
    if any(e["data"]["skill"] != "post" for e in steps) or any(
        e["source"] == "recall" for e in events
    ):
        raise ValueError("single post task required")
    witnesses = [e for e in events if e["source"] == "witness"]
    goal = dict(
        run_id=run.run_id,
        clock_epoch=run.epoch,
        task_id=snapshots[0].task_id,
        profile_id=profile.sha256,
        skill="post",
        target_role="post",
        trigger_event_id=steps[0]["id"],
        timeout=time_fields(spec["deadline_ms"]),
    )
    feedback = []
    previous = ""
    last = ""
    for x in snapshots:
        if x.sighting is not None:
            last = (
                f"{run.run_id}/camera/{x.sighting.sequence}" if x.sighting.post else ""
            )
        if x.phase != previous:
            feedback.append(
                dict(
                    ms=x.ms,
                    fields=dict(
                        step=x.phase,
                        target_observation_id=last
                        if x.phase in ("approach", "settle")
                        else "",
                        held_resources=list(x.resources),
                        blocking_reason=x.report.reason
                        if x.phase in ("aborting", "held")
                        else "",
                    ),
                )
            )
            previous = x.phase
    final = snapshots[-1].outcome
    result = None
    if final:
        if steps[-1]["kind"] != final:
            raise ValueError("inconsistent terminal outcome")
        result = dict(
            outcome={"verified": 1, "aborted": 2, "canceled": 3}[final],
            reason=steps[-1]["data"]["reason"] or final,
            evidence_ids=[e["id"] for e in witnesses],
        )
    return dict(
        action="ExecuteTask", goal=goal, feedback=feedback, result=result
    ), witnesses


class Messages:
    def __init__(self, store, profile, run, journal_sha, witnesses):
        self.types = store.types
        self.profile = profile
        self.run = run
        self.ids = dict(run_id=run.run_id, clock_epoch=run.epoch)
        self.sha = journal_sha
        self.witnesses = witnesses
        self.arrival = ""
        self.rest = False

    def header(self, ms, frame="base_link"):
        return self.types["std_msgs/msg/Header"](
            stamp=self.types["builtin_interfaces/msg/Time"](**time_fields(ms)),
            frame_id=frame,
        )

    def ttl(self, ms):
        return self.types["builtin_interfaces/msg/Duration"](**time_fields(ms))

    def pose(self, x, y, z, yaw):
        point = self.types["geometry_msgs/msg/Point"](float(x), float(y), float(z))
        q = self.types["geometry_msgs/msg/Quaternion"](
            0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)
        )
        return self.types["geometry_msgs/msg/Pose"](point, q)

    def make(self, topic, **kwargs):
        return topic, self.types[TOPICS[topic]](**self.ids, **kwargs)

    def observation(self, image, task):
        post = image.post
        # Only planar position is constrained. Mark all other axes with a
        # large finite variance. A unit quaternion does not imply a heading.
        value = (0.0, 0.0, 0.0) if post is None else (*post.xy, post.height_m)
        variance = 1e6 if post is None else post.sigma_m**2
        cov = np.diag([variance, variance, 1e6, 1e6, 1e6, 1e6]).ravel()
        estimate = self.types["geometry_msgs/msg/PoseWithCovariance"](
            self.pose(*value, 0.0), cov
        )
        stamp = post.stamp if post else image.capture
        return self.make(
            "observation",
            header=self.header(stamp.ms, "odom"),
            sensor_id="virtual-front",
            sequence=image.sequence,
            observation_id=f"{self.run.run_id}/camera/{image.sequence}",
            calibration_id=image.calibration,
            model_id="post-prism-v2",
            role="post",
            track_id=task if post else "",
            ttl=self.ttl(self.profile.observation_ms),
            clock_uncertainty_ns=(image.capture.error_ms + image.paired.error_ms) * NS,
            pair_skew_ns=min(UNKNOWN, abs(image.capture.ms - image.paired.ms) * NS),
            quality=2 if post else 0,
            estimate=estimate,
            detection_score=0.0,
            reason=image.reason,
        )

    def records(self, x: Snapshot, seq: int):
        report = x.report
        frame = x.intent
        command = dict(task_id=x.task_id, permit_generation=x.generation)
        if frame and frame.generated_ms == x.ms:
            yield self.make(
                "intent",
                header=self.header(frame.generated_ms),
                **command,
                source_id="fixture-nav",
                sequence=frame.sequence,
                ttl=self.ttl(frame.ttl_ms),
                source_kind=int(frame.source),
                forward_mps=frame.mm_s * 0.001,
                yaw_rate_radps=frame.mrad_s * 0.001,
            )
        if x.sighting:
            yield self.observation(x.sighting, x.task_id)
        source_age = coverage_age = UNKNOWN
        if report.eligible:
            if not (
                frame
                and x.coverage
                and frame.sequence == report.sequence
                and x.ms < report.expires
                and (report.mm_s, report.mrad_s) == (frame.mm_s, frame.mrad_s)
                and frame.generation == report.generation == x.generation
            ):
                raise ValueError("unbound decision")
            source_age = x.ms - frame.generated_ms
            coverage_age = x.coverage.age(x.ms, self.run.epoch)
        yield self.make(
            "decision",
            header=self.header(x.ms),
            **command,
            decision_sequence=seq,
            selected_source="fixture-nav" if report.eligible else "",
            source_sequence=report.sequence,
            evidence_ids=[f"{self.run.run_id}/{self.run.epoch}/model/{seq}"],
            state=2
            if report.eligible
            else 1
            if x.phase in ("settle", "arrived", "held")
            else 0,
            reasons=[report.reason] + (["sink_only"] if x.suspended else []),
            source_age_upper_ms=source_age,
            coverage_age_upper_ms=coverage_age,
            feedback_confirmed=False,
        )

        def feedback(ms, device, quantity, value, unit, kind, sigma=0.0):
            ok = math.isfinite(value)
            return self.make(
                "feedback",
                header=self.header(ms),
                device_id=device,
                calibration_id="fixture-v1",
                sequence=seq,
                quantity=quantity,
                unit=unit,
                provenance=kind,
                value=float(value) if ok else 0.0,
                standard_uncertainty=sigma,
                valid=ok,
                reason="synthetic" if ok else "invalid_sample",
            )

        yield feedback(x.ms, "gate", "forward", report.mm_s * 0.001, "m/s", 1)
        yield feedback(x.ms, "gate", "yaw_rate", report.mrad_s * 0.001, "rad/s", 1)
        for side, speed in zip(("left", "right"), x.applied_mps, strict=True):
            yield feedback(x.ms, "mock-" + side, "rim_speed", speed, "m/s", 2)
        if x.motion:
            m = x.motion
            for wheel, speed in zip(WHEELS, m.rates, strict=True):
                yield feedback(m.stamp.ms, wheel, "rotation", speed, "rad/s", 4, 0.005)
            yield feedback(
                m.stamp.ms, "gyro", "yaw_rate", m.gyro_radps, "rad/s", 4, 0.0015
            )
        if x.pose_ms == x.ms:
            for topic, pose, name in (
                ("local", x.local, "odom"),
                ("global", x.global_pose, "map"),
            ):
                yield (
                    topic,
                    self.types[TOPICS[topic]](
                        self.header(x.ms, name),
                        self.pose(pose.x, pose.y, 0.0, pose.yaw),
                    ),
                )
        for e in self.witnesses:
            if e["ms"] != x.ms:
                continue
            if e["kind"] == "rest":
                self.rest = True
            if e["kind"] == "clearance":
                self.arrival = e["id"]
            yield self.make(
                "evidence",
                header=self.header(e["data"]["captured"]),
                task_id=x.task_id,
                event_id=e["id"],
                source_ids=[e["data"]["sample"]],
                calibration_set="fixture-v1",
                profile_id=self.profile.sha256,
                kind=e["kind"],
                artifact_key="journal.jsonl",
                sha256=self.sha,
                verified=True,
                reason="virtual_witness",
            )
        arrived = x.outcome == "verified"
        if arrived != bool(self.arrival):
            raise ValueError("missing clearance witness")
        yield self.make(
            "mission",
            header=self.header(x.ms),
            revision=seq,
            task_id=x.task_id,
            mission="synthetic_post",
            step=x.phase,
            control_mode="offline",
            selected_target=x.task_id,
            held_resources=list(x.resources),
            stopped_observed=self.rest,
            arrival_verified=arrived,
            arrival_evidence_id=self.arrival,
            blocking_reason="" if report.eligible or arrived else report.reason,
        )


def export(
    tape: Path, output: Path, profile: Profile, *, interfaces=None, storage="sqlite3"
):
    from rosbags.rosbag2 import Reader, StoragePlugin, Writer
    from .exchange_check import Audit

    plugin = {"sqlite3": StoragePlugin.SQLITE3, "mcap": StoragePlugin.MCAP}[storage]
    raw = tape.read_bytes()
    journal, ticks = inspect_tape(raw, profile)
    run = Journal.check(journal, profile).run
    spec = parse(raw[: raw.index(b"\n")])["task"]
    action, witnesses = task_records(journal, ticks, spec, profile)
    store = definitions(interfaces)
    factory = Messages(store, profile, run, digest(journal), witnesses)
    counts = Counter()
    with TemporaryDirectory() as tmp:
        bag = Path(tmp) / "review"
        with Writer(bag, version=8, storage_plugin=plugin) as writer:
            connections = {}
            for seq, tick in enumerate(ticks, 1):
                for name, msg in factory.records(tick, seq):
                    if name not in connections:
                        connections[name] = writer.add_connection(
                            PREFIX + name, TOPICS[name], typestore=store
                        )
                    writer.write(
                        connections[name],
                        tick.ms * NS,
                        store.serialize_cdr(msg, TOPICS[name]),
                    )
                    counts[name] += 1
        audit = Audit(profile, journal)
        with Reader(bag) as reader:
            for c, stamp, buf in reader.messages():
                audit.accept(
                    c.topic, c.msgtype, stamp, store.deserialize_cdr(buf, c.msgtype)
                )
        metrics = audit.finish(action)
        if metrics["counts"] != dict(counts) or metrics["ticks"] != len(ticks):
            raise ValueError("incomplete readback")
        files = {"journal.jsonl": journal, "task.json": canonical(action) + b"\n"}
        files.update({"review/" + p.name: p.read_bytes() for p in bag.iterdir()})
        result = dict(
            schema="rover-exchange-v1",
            scope="synthetic",
            storage=storage,
            run_id=run.run_id,
            profile=profile.sha256,
            tape_sha256=digest(raw),
            files={k: digest(v) for k, v in files.items()},
            **metrics,
        )
        for key, data in files.items():
            seal(output / key, data)
        seal(output / "receipt.json", canonical(result) + b"\n")
    return result
