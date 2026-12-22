"""Five-axis virtual fixture and independent, contact-based transfer witness."""

from __future__ import annotations

from dataclasses import asdict, replace
import math

import numpy as np

from ..delivery_trial import FIRST, frame, replay, sample
from ..records import canonical, digest, natural
from .calibration import calibrate, fixture
from .custody import Transfer
from .jaw import JawLoop
from .seat import correction
from .gripper import TABLE, HEIGHT, CLOSED, Gripper, pickup_path

FAULTS = (
    "none",
    "offset",
    "smooth",
    "slip",
    "drop_video",
    "stuck",
    "wrong_sign",
    "changed",
    "blocked",
    "stale",
)


def trial(
    seed=362,
    fault="none",
    *,
    detail=False,
    dt=0.002,
    offset=None,
    tilt=None,
    friction=None,
    mass=None,
    width=None,
    effort_n=None,
):
    """Optional offsets in metres and radians are experiment interventions."""
    if fault not in FAULTS or dt not in (0.001, 0.002):
        raise ValueError("test_config")
    rng = np.random.default_rng(natural(seed))

    def value(override, lo, hi):
        return float(rng.uniform(lo, hi)) if override is None else float(override)

    source = (
        float(rng.uniform(0.448, 0.511)),
        float(rng.uniform(0.045, 0.090)),
        TABLE + HEIGHT,
    )
    target = (
        float(rng.uniform(0.448, 0.511)),
        float(rng.uniform(-0.117, -0.064)),
        TABLE + HEIGHT,
    )
    axis = float(rng.uniform(-0.15, 0.15))
    lateral = 0.031 if fault == "offset" else value(offset, -0.004, 0.004)
    yaw = value(tilt, -0.04, 0.04)
    mu = 0.018 if fault == "smooth" else value(friction, 0.58, 1.0)
    kg = value(mass, 0.145, 0.227)
    gap = value(width, 0.029, 0.035)
    if not (
        0 < mu <= 2
        and 0.02 <= kg <= 0.25
        and 0.020 <= gap <= 0.045
        and abs(yaw) <= 0.5
        and abs(lateral) <= 0.060
    ):
        raise ValueError("fixture_envelope")
    estimate = (
        source[0] - lateral * math.sin(axis),
        source[1] + lateral * math.cos(axis),
        source[2],
    )
    return transfer(
        seed,
        source,
        axis,
        gap,
        kg,
        mu,
        estimate,
        axis + yaw,
        target,
        detail=detail,
        dt=dt,
        fault=fault,
        tool=False,
        effort_n=effort_n,
    )


def transfer(
    seed,
    source,
    axis,
    gap,
    kg,
    mu,
    estimate,
    direction,
    target,
    *,
    detail=False,
    dt=0.002,
    fault="none",
    tool=True,
    speed=False,
    stabilize=False,
    stand=0.083,
    placement_offset=(0.0, 0.0),
    blocks=(),
    turn=0.0,
    effort_n=None,
    carrier=None,
):
    """The planner receives only the estimate, its axis and a fixed destination.

    Item pose and actual dimensions enter the physics and evaluation only.
    """
    survey = fixture(seed + 970)
    arm = calibrate(survey).arm
    if len(placement_offset) != 2 or not math.hypot(*placement_offset) <= 0.04:
        raise ValueError("placement_offset")
    release = (
        target[0] + placement_offset[0],
        target[1] + placement_offset[1],
        target[2],
    )
    path = pickup_path(arm, estimate, release, direction, stand=stand, turn=turn)
    sim = Gripper(
        source,
        axis,
        path[0],
        mass=kg,
        width=gap,
        friction=mu,
        dt=dt,
        tool=tool,
        blocks=blocks,
    )
    lateral = -(estimate[0] - source[0]) * math.sin(axis) + (
        estimate[1] - source[1]
    ) * math.cos(axis)
    yaw = math.remainder(direction - axis, math.pi)
    order = replace(FIRST, mass_kg=kg)
    run = Transfer(order, 1, capacity_kg=0.25, grip="parallel")
    regulator = JawLoop(effort_n) if effort_n is not None else None
    forces = []
    tape = []
    trace = []
    q = path[0]
    current = 0.0
    sequence = 0
    injected = False
    departed = False
    peak_carry = 0.0
    min_clearance = math.inf

    stop_event = None
    seat_m = 0.0
    pause_ms = None

    class Terminal(Exception):
        pass

    def observe(action):
        nonlocal sequence, departed, injected, min_clearance, peak_carry
        sequence += 1
        sensed = sim.sense()
        x = sample(order, action, sim.ms, sequence)
        if x.miss_m is not None:
            x = replace(x, miss_m=math.dist(sim.load.xpos[:2], target[:2]))
        # A fixed arm transfer remains stationary for every observation.
        x = replace(x, stationary_base=True, **sensed)
        if carrier and carrier.driving:
            if action != "travel":
                raise ValueError("arm_motion_while_driving")
            x = carrier.instrument(x)
        if fault == "stale" and action == "retain":
            x = replace(x, stamp=replace(x.stamp, ms=sim.ms - 80))
            injected = True
        if fault == "blocked" and action == "identify":
            x = replace(x, route_clear=False)
            injected = True
        if action == "travel":
            min_clearance = min(min_clearance, x.bottom_m)
            peak_carry = max(peak_carry, x.drift_m)
            if fault == "drop_video":
                x = replace(x, video=False)
                injected = True
            if fault == "changed":
                x = replace(x, assignment=replace(order, revision=2).fingerprint)
                injected = True
        if action == "arrive" and fault == "wrong_sign":
            x = replace(x, station="other")
            injected = True
        tape.append(frame(sim.ms, action, x))
        if detail:
            trace.append(
                [
                    sim.ms,
                    action,
                    *map(float, sim.tip.xpos),
                    *map(float, sim.load.xpos),
                    *map(float, sim.data.qpos[5:7]),
                    x.bottom_m,
                    x.drift_m,
                    x.load_n,
                ]
            )
        if run.apply(sim.ms, action, x) in ("held", "verified"):
            raise Terminal
        if regulator and (
            action == "close" or regulator.last is not None and not regulator.releasing
        ):
            left, right = map(float, sim.data.actuator_force[5:7])
            trim = None
            try:
                trim = regulator.update(
                    sim.ms,
                    left,
                    right,
                    contact=x.left and x.right,
                    release=action == "lower",
                )
            finally:
                if detail:
                    forces.append(
                        dict(ms=sim.ms, left_n=left, right_n=right, trim_m=trim)
                    )
        if action == "depart":
            departed = True

    def move(index, jaw, action, *, duration=0.0, final=None, waypoint=None):
        nonlocal q, current
        end = path[index] if waypoint is None else waypoint
        seconds = max(
            duration,
            (1.23 if speed else 1.45) * arm.minimum_duration(q, end),
            1.875 * float(abs(np.array(end) - q).max()) / (0.47 if speed else 0.123),
        )
        steps = sim.motion(q, end, current, jaw, seconds)
        interval = round(0.020 / dt)
        if speed:
            t = (np.arange(len(steps)) + 0.5) / len(steps)
            derivative = 30 * t * t * (1 - t) ** 2
            velocities = derivative[:, None] * (np.array(end) - q) / (dt * len(steps))
        if regulator and regulator.last is not None:
            steps[:, 5] = np.clip(steps[:, 5], 0.0, CLOSED)
        for i, request in enumerate(steps, 1):
            if regulator and regulator.last is not None:
                request[5] = regulator.request(float(request[5]), CLOSED)
            sim.step(request, velocities[i - 1] if speed else None, stabilize)
            if i == len(steps):
                if final or action:
                    observe(final or action)
            elif action and i % interval == 0 and len(steps) - i >= interval // 2:
                observe(action)
        q = end
        current = jaw

    def carry_sample():
        # Hold the lift pose and keep measuring independent jaw contacts.
        # The carrier advances the clock in exact base-period increments.
        fixed = np.r_[
            q, current if regulator is None else regulator.request(current, CLOSED)
        ]
        for _ in range(round(0.020 / dt)):
            sim.step(fixed, None, stabilize)
        if carrier.missing:
            return run.tick(sim.ms) != "held"
        try:
            observe("travel")
        except Terminal:
            return False
        return True

    try:
        move(0, 0.0, None, duration=0.15, final="identify")
        if fault in ("smooth", "offset"):
            injected = True
        move(1, 0.0, "approach")
        move(1, 0.0, "approach", duration=0.16)
        move(1, CLOSED, "approach", duration=0.36, final="close")
        sim.anchor()
        move(1, CLOSED, "raising", duration=0.12)
        move(2, CLOSED, "raising")
        move(2, CLOSED, "raising", duration=0.18, final="lift")
        move(2, CLOSED, "retain", duration=0.28, final="depart")
        if carrier:
            carrier.drive(sim, carry_sample, run)
            if run.terminal:
                raise Terminal
            if not carrier.arrived:
                raise ValueError("route_not_verified")
            if carrier.adapt:
                seat_m = correction(tape, carrier.entered, sim.ms)
                replanned = pickup_path(
                    arm,
                    estimate,
                    release,
                    direction,
                    stand=stand,
                    turn=turn,
                    seat_m=seat_m,
                )
                if replanned[:3] != path[:3]:
                    raise ValueError("lift_pose_mismatch")
                path = replanned
        if fault == "slip":
            for geom in [sim.item, *sim.pads]:
                sim.model.geom_friction[geom, 0] = 0.008
            injected = True
        move(3, CLOSED, "travel")
        move(3, CLOSED, "travel", duration=0.18, final="arrive")
        if carrier:
            sim.deck_samples = []
        if carrier and carrier.gentle:
            # Both rest-to-rest segments use the already swept joint chord.
            # Keep the same derivative bounds and custody observations.
            brake = tuple(0.92 * b + 0.08 * a for a, b in zip(path[3], path[4]))
            move(4, CLOSED, "lowering", waypoint=brake)
            pause_ms = sim.ms
            move(4, CLOSED, "lowering", duration=1.10)
        else:
            move(4, CLOSED, "lowering")
        move(4, CLOSED, "lowering", duration=0.22, final="lower")
        if fault == "stuck":
            injected = True
            move(4, CLOSED, "opening", duration=0.35, final="release")
        else:
            move(4, 0.0, "opening", duration=0.35)
            move(5, 0.0, "opening")
            move(5, 0.0, "opening", duration=0.14, final="release")
        move(5, 0.0, "verify", duration=0.18)
    except Terminal:
        pass
    except ValueError as exc:
        stop_event = dict(ms=sim.ms, reason=str(exc))
        run.stop(str(exc))
    if not run.terminal:
        run.stop("truncated")
    receipt = run.receipt()
    if tape and tape[-1]["ms"] == sim.ms and run.phase == "verified":
        # Verify the independent custody decision from the captured sensors.
        if receipt != replay(order, tape):
            raise ValueError("transfer_replay")
    if run.phase == "verified" and (
        sim.non_target_contact or not departed or not math.isfinite(min_clearance)
    ):
        raise ValueError("missing_witness")

    summary = dict(
        scope="synthetic-arm-and-free-load",
        base="fixed" if carrier is None else "transport",
        seat_m=seat_m,
        stop_event=stop_event,
        calibration_sha256=digest(survey),
        seed=seed,
        fault=fault,
        dt=dt,
        injected=injected,
        outcome=run.phase,
        reason=run.reason,
        possession=run.possession,
        tool=tool,
        mass_kg=kg,
        width_m=gap,
        friction=mu,
        lateral_m=lateral,
        yaw_error_rad=yaw,
        departed=departed,
        unintended_contact=sim.non_target_contact,
        obstacle_hit=sim.obstacle_hit,
        fixed_blocks=[asdict(b) for b in blocks],
        carry_clearance_m=min_clearance if math.isfinite(min_clearance) else None,
        carry_drift_m=peak_carry,
        peak_height_m=sim.highest,
        elapsed_ms=sim.ms,
        tracking_rad=sim.peak_error,
        peak_roll_nm=sim.peak_roll_torque,
        peak_jaw_n=sim.peak_jaw_effort,
        effort_setpoint_n=effort_n,
        peak_trim_m=regulator.peak if regulator else 0.0,
        stand_m=stand,
        velocity_compensation=speed,
        roll_feedback=stabilize,
        final_error_m=math.dist(sim.load.xpos[:2], target[:2]),
        turn_rad=turn,
        heading_error_rad=math.remainder(
            math.atan2(float(sim.load.xmat[3]), float(sim.load.xmat[0])) - axis - turn,
            math.tau,
        ),
        placement_target=release,
        destination=target,
        source=source,
        inputs_sha256=digest(canonical(tape)),
        ledger_sha256=digest(canonical(receipt)),
        **(dict(inputs=tape, ledger=receipt, trace=trace) if detail else {}),
    )
    if carrier:
        samples_n = sim.deck_samples or []
        sim.deck_samples = None  # Freeze before the separate post-hold observation.
        summary.update(
            seating_profile="seat-2",
            gentle=carrier.gentle,
            pause_ms=pause_ms,
            deck_start_ms=sim.ms - round(1000 * dt * len(samples_n))
            if samples_n
            else None,
            peak_deck_n=max(samples_n, default=None),
            deck_samples_n=samples_n,
        )
    if detail:
        samples = settle(sim, target)
        summary.update(
            jaw_feedback=forces,
            hold=samples,
            hold_sha256=digest(canonical(samples)),
            survey_csv=survey.decode("ascii"),
        )
    return summary


def settle(sim, target):
    """Observe the same plant for 300 ms with the final reference frozen.

    Do not drive toward a different configuration after a fault. Preserve
    the simulated gravity compensation and the last requested jaw gap.
    An incomplete series is evidence of a failed hold.
    """
    samples = []
    fixed = np.r_[sim.data.ctrl[:5] - sim.offset, sim.data.ctrl[5]]
    for _ in range(15):
        try:
            for _ in range(round(0.020 / sim.dt)):
                sim.step(fixed)
        except ValueError:
            break
        x = sim.sense()
        samples.append(
            dict(
                ms=sim.ms,
                arm_rad_s=sim.data.qvel[:5].tolist(),
                jaw_m_s=sim.data.qvel[5:7].tolist(),
                item_m_s=sim.data.qvel[7:10].tolist(),
                item_rad_s=sim.data.qvel[10:13].tolist(),
                center_m=sim.load.xpos.tolist(),
                miss_m=math.dist(sim.load.xpos[:2], target[:2]),
                unintended_contact=sim.non_target_contact,
                **x,
            )
        )
    return samples
