"""Closed loop over simulated sensors and independently scored truth.

The evaluator receives snapshots after each policy decision. It never supplies
pose, arrival, contact or success to the controller.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import numpy as np

from .chassis import Chassis
from .camera import Post, Rig, render
from .clock import Stamp
from .drive import Geometry, Plant, Response
from .executive import Phase
from .geometry import Pose, wrap
from .localization import Fix, Motion
from .navigation import fixture_graph
from .planning import Terrain
from .ranging import simulate_scan
from .records import Journal, Profile, Run, digest, natural
from .route_policy import Inputs, RoutePolicy, TaskSpec

FAULTS = (
    "none",
    "jump",
    "radio",
    "stop",
    "cancel",
    "coverage",
    "frozen_scan",
    "imu",
    "gnss",
    "datum",
    "tf",
    "host",
    "bus",
    "occlusion",
    "wrong_id",
    "frozen_camera",
    "depth",
    "reset",
    "blocked",
    "witness",
    "skew",
)
CAMERA_FAULTS = {"occlusion", "wrong_id", "frozen_camera", "depth", "reset", "skew"}


@dataclass(frozen=True, slots=True)
class Scene:
    seed: int
    start: Pose
    initial: Pose
    post: Post
    task: TaskSpec
    obstacles: tuple[tuple[float, float, float], ...]
    terrain: Terrain
    brightness: float
    grip: float


def scene(seed: int) -> Scene:
    rng = np.random.default_rng(natural(seed, 0, 2**32 - 1))

    def draw(a, b):
        return float(rng.uniform(a, b))

    start = Pose(2.0, 6.4 + draw(-0.5, 0.5), draw(-0.4, 0.4))
    initial = Pose(
        start.x + draw(-0.05, 0.05),
        start.y + draw(-0.05, 0.05),
        start.yaw + draw(-0.02, 0.02),
    )
    east, north = 15.4 + draw(-0.25, 0.25), 6.6 + draw(-0.3, 0.3)
    post = Post(
        east,
        north,
        draw(0.76, 1.03),
        math.pi + draw(-math.pi / 3, math.pi / 3),
        1 + seed % 2,
    )
    task = TaskSpec(
        post.marker_id, (east + draw(-0.16, 0.16), north + draw(-0.18, 0.18)), 0.0
    )
    side = -1 if seed % 2 else 1
    obstacles = (
        (7.5 + draw(-0.5, 0.5), 6.4 + draw(-0.3, 0.3), draw(0.83, 1.15)),
        (10.0, 6.6 + side * 3.4, 0.68),
        (5.5, 6.6 + side * 3.1, 0.76),
    )
    y, x = np.indices((95, 123), dtype=float) * 0.15
    z = 0.76 * np.exp(-((x - 7.5) ** 2 + (y - 6.4) ** 2) / 5.7) + 0.025 * np.sin(
        0.9 * x + 0.7 * y
    )
    forbidden = np.zeros_like(z, bool)
    for ox, oy, r in (*obstacles, (*task.hint, 0.4)):
        forbidden |= (x - ox) ** 2 + (y - oy) ** 2 <= (r + 0.11) ** 2
    terrain = Terrain(z, forbidden, 0.15, (0.0, 0.0), 1.08)
    return Scene(
        seed,
        start,
        initial,
        post,
        task,
        obstacles,
        terrain,
        draw(0.55, 1.1),
        draw(0.91, 0.99),
    )


HAZARDS = ("none", "near", "ridge", "bend", "double", "wall", "terminal")


def hidden_obstacles(s: Scene, layout: str):
    """Unsurveyed cylinders, known only by the sensor model and scorer."""
    if layout not in HAZARDS:
        raise ValueError("unknown_layout")
    rng = np.random.default_rng(9321 + s.seed)

    def rock(x, y):
        return (
            x + float(rng.uniform(-0.23, 0.23)),
            (y if s.seed % 2 else 12.8 - y) + float(rng.uniform(-0.30, 0.30)),
            float(rng.uniform(0.31, 0.58)),
        )

    if layout == "near":
        return (rock(4.90, 9.30),)
    if layout == "ridge":
        return (rock(7.40, 10.35),)
    if layout == "bend":
        return (rock(10.45, 9.50),)
    if layout == "double":
        return (rock(4.9, 9.3), rock(9.65, 10.12))
    if layout == "wall":
        return tuple((7.4, float(i), 0.63) for i in range(15))
    if layout == "terminal":
        return ((s.task.hint[0] - 2.85, s.task.hint[1], 0.42),)
    return ()


class Sensors:
    def __init__(self, s: Scene, fault: str):
        self.scene = s
        self.fault = fault
        self.rng = np.random.default_rng(s.seed + 603)
        self.camera_rng = np.random.default_rng(s.seed + 713)
        self.seq = 0
        self._next = None
        self._scan = None
        self._fixes = {}
        self._last = 0.0
        self.trigger = None

    def read(self, ms: int, plant: Plant, phase: str) -> Inputs:
        s = self.scene
        rng = self.rng
        if self.trigger is None and self.fault != "none":
            ready = (
                phase == "approach"
                if self.fault in CAMERA_FAULTS
                else phase == "settle"
                if self.fault == "witness"
                else ms >= 3000
            )
            if ready:
                self.trigger = ms
        fault = self.fault if self.trigger is not None else "none"
        pose = plant.pose
        rates = tuple(
            float(v) for v in np.asarray(plant.rates) + rng.normal(0, 0.005, 6)
        )
        yaw_rate = (self._last + plant.w) / 2 + 0.004 + float(rng.normal(0, 0.0015))
        self._last = plant.w
        motion = Motion(Stamp(1, ms, 1), rates, yaw_rate)
        if fault == "imu":
            motion = replace(motion, gyro_radps=math.nan)
        if ms % 200 == 0 and fault != "gnss":
            x, y = pose.point(0.22, -0.08)
            jump = 4.0 if fault == "jump" and ms == self.trigger else 0.0
            fix = Fix(
                Stamp(1, ms, 1),
                x + float(rng.normal(0, 0.03)) + jump,
                y + float(rng.normal(0, 0.03)),
                0.03,
                "other" if fault == "datum" else "local-enu-v1",
                wrap(pose.yaw + float(rng.normal(0, 0.013))),
                0.013,
            )
            self._fixes[ms + (80 if ms else 0)] = fix
        circles = (
            *s.obstacles,
            (s.post.east, s.post.north, s.post.face_m / math.sqrt(3)),
        )
        if ms % 40 == 0 and fault != "frozen_scan":
            self._scan = simulate_scan(pose, circles, Stamp(1, ms, 1), rng)
        scan = self._scan
        if fault in ("blocked", "coverage", "witness"):
            d = scan.metres.copy()
            if fault == "blocked":
                d[:4] = 0.84
            elif fault == "coverage":
                d[:6] = np.nan
            else:
                d[:] = 7.0
            scan = replace(scan, metres=d)
        image = self._next
        self._next = None
        if (
            phase in ("acquire", "approach", "settle")
            and ms % 100 in (0, 40)
            and fault != "frozen_camera"
        ):
            self.seq += 1
            post = replace(s.post, marker_id=3) if fault == "wrong_id" else s.post
            self._next = render(
                Rig(),
                pose,
                (post,),
                Stamp(2 if fault == "reset" else 1, ms, 1),
                self.seq,
                self.camera_rng,
                brightness=s.brightness,
                occluded=fault == "occlusion",
                range_bias=0.16 if fault == "depth" else 0.0,
            )
            if fault == "skew":
                self._next = replace(self._next, depth_stamp=Stamp(1, ms + 15, 1))
        graph = fixture_graph()
        if fault == "tf":
            graph = replace(graph, transforms=graph.transforms[:-1])
        return Inputs(
            motion,
            self._fixes.pop(ms, None),
            scan,
            image,
            graph,
            link=not (fault == "radio" and ms - self.trigger < 300),
            cancel=fault == "cancel",
            external_stop=fault in ("stop", "bus"),
        )


def independent_gap(base: Pose, x: float, y: float) -> float:
    """Point-to-segment reference, independent of Footprint.clearance."""
    corners = [
        base.point(a, b)
        for a, b in ((0.60, 0.51), (0.60, -0.51), (-0.62, -0.51), (-0.62, 0.51))
    ]
    distances = []
    inside = True
    for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1]):
        dx, dy = bx - ax, by - ay
        t = min(1.0, max(0.0, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)))
        distances.append(math.hypot(ax + dx * t - x, ay + dy * t - y))
        inside &= dx * (y - ay) - dy * (x - ax) <= 0.0
    return 0.0 if inside else min(distances)


@dataclass(slots=True)
class Result:
    summary: dict
    journal: bytes
    trace: list
    plan: dict


def run_route(
    seed: int = 211,
    fault: str = "none",
    *,
    profile: Profile | None = None,
    slope_weight: float = 1.0,
    owner: str = "local-review",
    capture=None,
    load_fixture=None,
    mapping=False,
    layout="none",
    detour_weight=10.0,
    supervision="off",
) -> Result:
    if fault not in FAULTS:
        raise ValueError("unknown fault")
    profile = profile or Profile.read()
    s = scene(seed)
    extra = hidden_obstacles(s, layout)
    if extra:
        s = replace(s, obstacles=s.obstacles + extra)
    suffix = f"-{supervision}" if supervision != "off" else ""
    run = Run(f"route-{seed}-{fault}{suffix}", 1, seed, owner, profile.sha256)
    shadow = None
    if supervision != "off":
        from .shadow_trial import ShadowTrial

        shadow = ShadowTrial(run, s.task, supervision)
    j = Journal(run)
    sensors = Sensors(s, fault)
    policy = RoutePolicy(
        profile,
        j,
        s.terrain,
        fixture_graph(),
        s.initial,
        s.task,
        slope_weight=slope_weight,
        mapping=mapping,
        detour_weight=detour_weight,
        segment=shadow.segment if shadow else None,
    )
    plant = Plant(
        s.start,
        Geometry(0.139, 0.141, 0.965),
        Response(1, 0.11, 0.99),
        Response(2, 0.13, 1.01),
    )
    chassis = Chassis(policy)
    if capture is not None:
        capture.begin(
            run,
            s.initial,
            s.terrain,
            s.task,
            slope_weight,
            mapping=mapping,
            detour_weight=detour_weight,
            segment=shadow.segment if shadow else None,
        )
    trace = []
    driven = 0.0
    closest = math.inf
    eligibility_after_hold = blind = 0
    hold_time = rest_time = None
    ever_moving = False
    max_age = 0
    terminal_ticks = 0
    last_reason = ""
    bad_green = False
    abort_ms = None
    green_ms = None
    for ms in range(0, s.task.deadline_ms + 3001, profile.period_ms):
        before = policy.phase
        data = sensors.read(ms, plant, before)
        if shadow:
            data = shadow.measure(ms, plant.pose, data)
        # The fixture uses actual simulated motion to perturb a free payload.
        # Only its interlock reaches the controller. The tape records the
        # resulting stop input, never the simulator's pose or accelerations.
        if load_fixture is not None:
            ok = load_fixture.sample(ms, plant.v, plant.w)
            if ok is not True:
                data = replace(data, external_stop=True)
        suspended = (
            fault == "host"
            and sensors.trigger is not None
            and ms - sensors.trigger < 300
        )
        injection = fault if ms == sensors.trigger else None
        if capture is not None:
            capture.record(ms, data, suspended, injection)
        report, left, right = chassis.update(ms, data, suspended, injection)
        last_reason = report.reason
        requested = abs(left) + abs(right) > 0.0
        if shadow:
            shadow.score(ms, plant.pose, requested, policy.body)
        if requested:
            ever_moving = True
            if hold_time is not None:
                eligibility_after_hold += 1
            if (
                data.scan.stamp.age(ms, 1) >= profile.coverage_ms
                or not np.isfinite(data.scan.metres).all()
                or (policy.phase == "approach" and ms >= policy.lock.expires)
            ):
                blind += 1
        if hold_time is None and (
            policy.phase in ("aborting", "settle", "arrived", "held")
            or (suspended and not report.eligible)
        ):
            hold_time = ms
        if (
            hold_time is not None
            and rest_time is None
            and abs(plant.v) < 0.01
            and abs(plant.w) < 0.015
        ):
            rest_time = ms
        if report.eligible and policy.phase == "approach":
            current = policy.lock.target(ms)
            if current:
                max_age = max(max_age, current.stamp.age(ms, 1))
        post_gap = independent_gap(plant.pose, s.post.east, s.post.north)
        margin = min(
            [post_gap - s.post.face_m / math.sqrt(3)]
            + [independent_gap(plant.pose, cx, cy) - r for cx, cy, r in s.obstacles]
        )
        closest = min(closest, margin)
        if (
            ms % 100 == 0
            or policy.phase != before
            or suspended
            or ms == sensors.trigger
        ):
            p = policy.odom.global_pose
            step = dict(
                ms=ms,
                phase=policy.phase,
                pose=[plant.pose.x, plant.pose.y, plant.pose.yaw],
                estimate=[p.x, p.y, p.yaw],
                v=plant.v,
                w=plant.w,
                request=[report.mm_s, report.mrad_s],
                applied=[left, right],
                gap_m=post_gap,
                margin_m=margin,
                decision=report.reason,
                expires=report.expires,
                camera=policy.lock.reason,
                held=hold_time is not None,
            )
            if shadow:
                step.update(
                    c2=data.status.c2,
                    writer=data.link,
                    remaining_s=data.status.reserve_s,
                    lamp="flashing_green"
                    if policy.outcome == Phase.VERIFIED
                    else "red",
                )
            trace.append(step)
        if policy.phase == "aborting" and abort_ms is None:
            abort_ms = ms
        if policy.outcome == Phase.VERIFIED:
            if green_ms is None:
                green_ms = ms
            bad_green |= (
                not 0.4 <= post_gap <= 1.0
                or abs(plant.v) >= 0.01
                or abs(plant.w) >= 0.015
                or requested
            )
        if policy.outcome is not None:
            terminal_ticks += 1
            if terminal_ticks > 20:
                break
        if (
            policy.phase == "aborting"
            and abort_ms is not None
            and ms - abort_ms >= 2500
        ):
            break
        grip = s.grip if 5.0 < plant.pose.x < 9.5 else 1.0
        prior = plant.pose
        plant.step(
            left,
            right,
            enabled=report.eligible
            and not chassis.bus.fault
            and not (
                shadow is not None
                and shadow.mode == "stall"
                and shadow.trip is not None
            ),
            grip=(grip, grip),
        )
        driven += math.hypot(plant.pose.x - prior.x, plant.pose.y - prior.y)
    green = policy.outcome == Phase.VERIFIED
    witness = (
        0.4 <= post_gap <= 1.0
        and closest > 0
        and rest_time is not None
        and abs(plant.v) < 0.01
        and abs(plant.w) < 0.015
        and not blind
        and not eligibility_after_hold
    )
    raw = j.data()
    summary = dict(
        scope="synthetic",
        seed=seed,
        fault=fault,
        trigger_ms=sensors.trigger,
        elapsed_ms=ms,
        outcome=policy.outcome.value if policy.outcome else "unconfirmed_hold",
        reason=policy.reason or ("range_and_rest" if green else last_reason),
        verified_ms=green_ms,
        verified=green,
        independent_in_band=bool(witness),
        false_green=bool(green and (bad_green or not witness)),
        contact=bool(closest <= 0),
        blind_ticks=blind,
        resume_ticks=eligibility_after_hold,
        moved=ever_moving,
        minimum_clearance_m=closest,
        final_gap_m=post_gap,
        estimated_gap_m=policy.target_gap,
        hold_ms=hold_time,
        rest_ms=rest_time,
        rejected_fixes=policy.rejected_fixes,
        latest_target_age_max_ms=max_age,
        frames=sensors.seq,
        path_length_m=policy.path.length_m,
        journal_sha256=digest(raw),
    )
    details = {}
    if mapping or extra:
        summary.update(
            mapping=mapping,
            layout=layout,
            driven_m=driven,
            detours=len(policy.revisions),
            detour_weight=detour_weight if mapping else 0.0,
            map=policy.scan_map.summary(ms) if mapping else None,
        )
        details = dict(unsurveyed=extra, revisions=policy.revisions)
    if shadow:
        summary["supervision"] = shadow.summary()
        details["segment"] = asdict(shadow.segment)
    return Result(
        summary,
        raw,
        trace,
        dict(
            obstacles=s.obstacles,
            post=asdict(s.post),
            hint=s.task.hint,
            waypoints=policy.path.points,
            **details,
            initial=asdict(s.initial),
        ),
    )
