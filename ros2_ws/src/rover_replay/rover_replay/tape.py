"""Bounded lossless, observation-only playback. No simulator import."""

from __future__ import annotations

from base64 import b64encode, b64decode
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import zlib

import numpy as np
from perception.post_observation import Camera

from .camera import RGBD
from .chassis import Chassis
from .clock import Stamp
from .geometry import Pose
from .guard import Report
from .post_lock import LocalPost
from .wire import Frame
from .localization import Fix, Motion
from .navigation import Graph, fixture_graph
from .planning import Terrain
from .ranging import Scan
from .records import Journal, Profile, Run, canonical, digest, natural, parse, seal
from .route_policy import Inputs, RoutePolicy, TaskSpec
from .supervision import Segment, Status


def _pack(x, dtype):
    return b64encode(
        zlib.compress(np.asarray(x, dtype=dtype).tobytes(), level=1)
    ).decode("ascii")


def _unpack(raw, dtype, shape):
    size = math.prod(shape) * np.dtype(dtype).itemsize
    if not 0 < size <= 8_000_000 or len(raw) > size * 2 + 100:
        raise ValueError("unexpected array extent")
    try:
        stream = zlib.decompressobj()
        data = stream.decompress(b64decode(raw, validate=True), size + 1)
    except zlib.error as exc:
        raise ValueError("corrupt array") from exc
    if len(data) != size or not stream.eof or stream.unused_data:
        raise ValueError("truncated or oversized array")
    return np.frombuffer(data, dtype=dtype).reshape(shape)


class Tape:
    def __init__(self):
        self.lines = []

    def begin(
        self,
        run,
        initial,
        terrain,
        task,
        slope_weight,
        *,
        mapping=False,
        detour_weight=10.0,
        segment=None,
        recall=False,
    ):
        if self.lines:
            raise ValueError("single run per tape")
        head = dict(
            schema="rover-tape-v2-map" if mapping else "rover-tape-v1",
            run=asdict(run),
            initial=asdict(initial),
            task=asdict(task),
            shape=terrain.elevation.shape,
            elevation=_pack(terrain.elevation, "<f8"),
            exclusions=_pack(terrain.exclusions, "?"),
            origin=terrain.origin,
            resolution=terrain.resolution,
            inflation=terrain.inflation_m,
            limit=terrain.grade_limit_deg,
            slope_weight=slope_weight,
        )
        if mapping:
            head["detour_weight"] = detour_weight
        self.monitored = segment is not None
        if self.monitored:
            head.update(
                schema="rover-tape-v3-segment", mapping=mapping, segment=asdict(segment)
            )
        self.recall = recall
        if recall:
            if self.monitored or type(recall) is not bool:
                raise ValueError("invalid recall tape")
            head.update(schema="rover-tape-v4-recall", mapping=mapping)
        self.lines = [canonical(head)]

    def record(self, ms, data, suspended, injection, *, order=None):
        row = dict(
            ms=ms,
            suspended=suspended,
            injection=injection,
            link=data.link,
            cancel=data.cancel,
            stop=data.external_stop,
            graph=asdict(data.graph),
            motion=None,
            fix=None,
            image=None,
            scan=dict(
                stamp=asdict(data.scan.stamp), rays=_pack(data.scan.metres, "<f8")
            ),
        )
        if self.recall:
            row["order"] = asdict(order) if order is not None else None
        elif order is not None:
            raise ValueError("unexpected order")
        if self.monitored:
            row["status"] = asdict(data.status) if data.status is not None else None
        elif data.status is not None:
            raise ValueError("unexpected supervision")
        if data.motion:
            m = asdict(data.motion)
            if not math.isfinite(m["gyro_radps"]):
                m["gyro_radps"] = None
            row["motion"] = m
        if data.fix:
            row["fix"] = asdict(data.fix)
        v = data.image
        if v:
            row["image"] = dict(
                stamp=asdict(v.stamp),
                depth_stamp=asdict(v.depth_stamp),
                seq=v.seq,
                calibration=v.calibration,
                camera=asdict(v.camera),
                gray=_pack(v.gray, "u1"),
                depth=_pack(v.depth, "<f4"),
            )
        self.lines.append(canonical(row))

    def data(self, journal: bytes) -> bytes:
        if len(self.lines) < 2:
            raise ValueError("empty tape")
        body = b"\n".join(self.lines) + b"\n"
        return (
            body
            + canonical(
                dict(
                    ticks=len(self.lines) - 1,
                    sha256=digest(body),
                    journal_sha256=digest(journal),
                )
            )
            + b"\n"
        )


def _decode(row):
    m = row["motion"]
    motion = (
        None
        if m is None
        else Motion(
            Stamp(**m["stamp"]),
            tuple(m["rates"]),
            m["gyro_radps"] if m["gyro_radps"] is not None else math.nan,
        )
    )
    f = row["fix"]
    fix = None if f is None else Fix(**{**f, "stamp": Stamp(**f["stamp"])})
    g = row["graph"]
    graph = Graph(
        **{
            **g,
            "active": tuple(g["active"]),
            "transforms": tuple(tuple(t) for t in g["transforms"]),
        }
    )
    v = row["image"]
    image = None
    if v is not None:
        c = Camera(**v["camera"])
        shape = c.height, c.width
        image = RGBD(
            Stamp(**v["stamp"]),
            Stamp(**v["depth_stamp"]),
            v["seq"],
            v["calibration"],
            c,
            _unpack(v["gray"], "u1", shape),
            _unpack(v["depth"], "<f4", shape),
        )
    s = row["scan"]
    scan = Scan(Stamp(**s["stamp"]), _unpack(s["rays"], "<f8", (180,)))
    if any(type(row[k]) is not bool for k in ("link", "cancel", "stop", "suspended")):
        raise ValueError("invalid event flags")
    status = row.get("status")
    if status is not None:
        status = Status(**{**status, "stamp": Stamp(**status["stamp"])})
    return Inputs(
        motion, fix, scan, image, graph, row["link"], row["cancel"], row["stop"], status
    )


@dataclass(frozen=True, slots=True)
class ImageResult:
    sequence: int
    calibration: str
    capture: Stamp
    paired: Stamp
    post: LocalPost | None
    reason: str


@dataclass(frozen=True, slots=True)
class Snapshot:
    ms: int
    task_id: str
    generation: int
    phase: str
    outcome: str
    resources: tuple[str, ...]
    suspended: bool
    intent: Frame | None
    report: Report
    coverage: Stamp | None
    applied_mps: tuple[float, float]
    motion: Motion | None
    sighting: ImageResult | None
    pose_ms: int
    local: Pose
    global_pose: Pose


def play(raw: bytes, profile: Profile) -> bytes:
    return _replay(raw, profile, None)


def inspect_tape(raw: bytes, profile: Profile) -> tuple[bytes, tuple[Snapshot, ...]]:
    """No external callbacks or partial results before strict journal equality."""
    snapshots = []
    journal = _replay(raw, profile, snapshots)
    return journal, tuple(snapshots)


def _replay(raw: bytes, profile: Profile, snapshots: list[Snapshot] | None) -> bytes:
    if not raw.endswith(b"\n") or len(raw) > 256_000_000:
        raise ValueError("invalid tape")
    lines = raw.splitlines(keepends=True)
    if not 3 <= len(lines) <= 5002:
        raise ValueError("tick count")
    footer = parse(lines[-1])
    if footer["ticks"] != len(lines) - 2 or footer["sha256"] != digest(
        b"".join(lines[:-1])
    ):
        raise ValueError("tape checksum")
    h = parse(lines[0])
    run = Run(**h["run"])
    if (
        h["schema"]
        not in (
            "rover-tape-v1",
            "rover-tape-v2-map",
            "rover-tape-v3-segment",
            "rover-tape-v4-recall",
        )
        or run.profile_sha256 != profile.sha256
    ):
        raise ValueError("unknown tape schema or profile")
    shape = tuple(natural(n, 3, 2048) for n in h["shape"])
    if len(shape) != 2:
        raise ValueError("raster dimensions")
    grid = Terrain(
        _unpack(h["elevation"], "<f8", shape),
        _unpack(h["exclusions"], "?", shape),
        h["resolution"],
        tuple(h["origin"]),
        h["inflation"],
        grade_limit_deg=h["limit"],
    )
    j = Journal(run)
    monitored = h["schema"] == "rover-tape-v3-segment"
    mapping = h["schema"] == "rover-tape-v2-map"
    segment = None
    recall = h["schema"] == "rover-tape-v4-recall"
    policy_type, chassis_type = RoutePolicy, Chassis
    if recall:
        from .recall import Order, RecallPolicy, RecallChassis

        if "segment" in h:
            raise ValueError("recall supervision")
        policy_type, chassis_type = RecallPolicy, RecallChassis
        mapping = h["mapping"]
    elif monitored:
        mapping = h["mapping"]
        part = h["segment"]
        segment = Segment(
            **{**part, "target": tuple(part["target"]), "bounds": tuple(part["bounds"])}
        )
    elif "segment" in h or "mapping" in h:
        raise ValueError("unknown supervision")
    policy = policy_type(
        profile,
        j,
        grid,
        fixture_graph(),
        Pose(**h["initial"]),
        TaskSpec(**h["task"]),
        slope_weight=h["slope_weight"],
        mapping=mapping,
        segment=segment,
        detour_weight=h.get("detour_weight", 0.0),
    )
    chassis = chassis_type(policy)
    used_scan = None
    for tick, line in enumerate(lines[1:-1]):
        row = parse(line)
        if natural(row["ms"]) != tick * profile.period_ms:
            raise ValueError("clock gap or reorder")
        if ("status" in row) != monitored:
            raise ValueError("missing or unexpected status")
        data = _decode(row)
        ms, suspended = row["ms"], row["suspended"]
        if ("order" in row) != recall:
            raise ValueError("missing or unexpected order")
        extra = {}
        if recall and row["order"] is not None:
            instruction = row["order"]
            extra["order"] = Order(
                **{**instruction, "stamp": Stamp(**instruction["stamp"])}
            )
        report, left, right = chassis.update(
            ms, data, suspended, row["injection"], **extra
        )
        if snapshots is not None:
            sighting = None
            if not suspended and policy.sighting is not None:
                v = data.image
                sighting = ImageResult(
                    v.seq, v.calibration, v.stamp, v.depth_stamp, *policy.sighting
                )
            # A suspended tick can only report the previous sink state. A newer
            # scan arriving during that gap did not qualify that decision.
            if not suspended:
                used_scan = data.scan.stamp if report.eligible else None
            resources = tuple(
                sorted(
                    k for k, v in policy.executive.locks.items() if v == policy.task_id
                )
            )
            snapshots.append(
                Snapshot(
                    ms,
                    policy.task_id,
                    policy.generation,
                    policy.phase,
                    policy.outcome.value if policy.outcome else "",
                    resources,
                    suspended,
                    policy.last_intent,
                    report,
                    used_scan if report.eligible else None,
                    (left, right),
                    data.motion,
                    sighting,
                    policy.odom.ms,
                    policy.odom.local,
                    policy.odom.global_pose,
                )
            )
    result = j.data()
    if digest(result) != footer["journal_sha256"]:
        raise ValueError("decision journal diverged")
    return result


def export_route(folder: Path, result, tape: Tape | None):
    """Write evidence last so a partial export cannot look complete."""
    artifacts = {
        "journal.jsonl": result.journal,
        "summary.json": canonical(result.summary) + b"\n",
        "evaluation.json": canonical(dict(trace=result.trace, plan=result.plan))
        + b"\n",
    }
    if tape:
        artifacts["sensors.jsonl"] = tape.data(result.journal)
    for key, data in artifacts.items():
        seal(folder / key, data)
    seal(
        folder / "receipt.json",
        canonical(
            dict(scope="synthetic", files={k: digest(v) for k, v in artifacts.items()})
        )
        + b"\n",
    )
