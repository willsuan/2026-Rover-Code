"""Couple a free payload on a stationary arm to a moving virtual chassis.

Only the simulated payload dynamics use linear and angular acceleration.
Only the retention interlock crosses into the route controller. No real
base, arm command, transport, force rating or claim of vehicle stability.
"""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np

from .records import Profile, canonical, digest, natural, seal, parse
from .route_trial import run_route
from .tape import Tape, export_route, play
from .manip.gripper import TABLE, HEIGHT
from .manip.pick_trial import transfer

ROUTE_FAULTS = (
    "radio",
    "cancel",
    "stop",
    "witness",
    "host",
    "wrong_id",
    "coverage",
    "datum",
    "imu",
    "bus",
    "blocked",
    "reset",
)
LOAD_FAULTS = ("lost_video", "lost_case", "stale", "silence", "slide", "host_and_load")
FAULTS = ("none", "pickup_blocked", "wrong_sign", *LOAD_FAULTS, *ROUTE_FAULTS)


def acceleration(v0, w0, v, w, position, relative, dt=0.020):
    """Equivalent inertial acceleration in a level body frame.

    Origin translation, planar yaw acceleration, centrifugal and Coriolis
    terms. This is the acceleration to subtract from a free load in that
    frame. Chassis roll, elevation, arm flexibility and traction feedback
    from payload inertia are excluded.
    """
    x, y = position
    vx, vy = relative
    omega = 0.5 * (w + w0)
    alpha = (w - w0) / dt
    return (
        (v - v0) / dt - alpha * y - omega**2 * x - 2 * omega * vy,
        0.5 * (v + v0) * omega + alpha * x - omega**2 * y + 2 * omega * vx,
        alpha,
    )


class Carrier:
    def __init__(self, seed, fault, profile, record, adapt, gentle):
        self.adapt = adapt
        self.gentle = adapt and gentle
        self.seed = seed
        self.fault = fault
        self.profile = profile
        self.tape = Tape() if record else None
        self.route = None
        self.driving = False
        self.arrived = False
        self.ms = None
        self.entered = None
        self.first_loss = None
        self.injected = None
        self.missing = False
        self.linear = self.angular = 0.0
        self.peak_accel = 0.0
        self.max_forward = 0.0
        self.max_side = 0.0
        self.log = []

    def instrument(self, x):
        obs = replace(x, stationary_base=False)
        if self.injected is not None:
            if self.fault in ("lost_video", "host_and_load"):
                obs = replace(obs, video=False)
            if self.fault == "stale":
                obs = replace(obs, stamp=replace(obs.stamp, ms=obs.stamp.ms - 80))
            if self.fault == "lost_case":
                obs = replace(obs, item="other-case")
        return obs

    def drive(self, sim, observe, custody):
        if (
            self.driving
            or self.entered is not None
            or custody.phase != "carrying"
            or custody.possession != "retained"
        ):
            raise ValueError("unconfirmed_departure")
        self.solver, self.observe, self.custody = sim, observe, custody
        self.entered = sim.ms
        self.driving = True
        nav_fault = (
            "host"
            if self.fault == "host_and_load"
            else self.fault
            if self.fault in ROUTE_FAULTS
            else "none"
        )
        try:
            self.route = run_route(
                self.seed,
                nav_fault,
                profile=self.profile,
                capture=self.tape,
                load_fixture=self,
            )
        finally:
            self.driving = False
            sim.data.xfrc_applied[sim.load.id, :] = 0
        # Only the navigation executive's terminal decision, never ground truth.
        self.arrived = (
            self.route.summary["outcome"] == "verified" and self.first_loss is None
        )

    def sample(self, ms, v, w):
        if ms != (0 if self.ms is None else self.ms + 20):
            raise ValueError("carrier_clock")
        self.ms = ms
        sim = self.solver
        ax, ay, alpha = acceleration(
            self.linear, self.angular, v, w, sim.load.xpos[:2], sim.data.qvel[7:9]
        )
        self.linear, self.angular = v, w
        mass = sim.model.body_mass[sim.load.id]
        force = sim.data.xfrc_applied[sim.load.id]
        force[:2] = -mass * ax, -mass * ay
        force[5] = -mass * (0.156**2 + 0.032**2) * alpha / 12
        self.peak_accel = max(self.peak_accel, float(math.hypot(ax, ay)))
        if (
            self.fault in LOAD_FAULTS
            and self.injected is None
            and ms >= (3020 if self.fault == "host_and_load" else 4000)
        ):
            self.injected = ms
            self.missing = self.fault == "silence"
            if self.fault == "slide":
                for geom in (*sim.pads, sim.item):
                    sim.model.geom_friction[geom, 0] = 0.008
        if ms > 0 and self.first_loss is None:
            try:
                retained = self.observe()
            except ValueError as exc:
                if str(exc) not in {
                    "tracking",
                    "pad_hit_table",
                    "pad_hit_other_part",
                    "trim_feedback",
                    "trim_request",
                }:
                    raise
                self.custody.stop(str(exc))
                retained = False
            if not retained:
                self.first_loss = ms
        # This is an evaluator-side envelope check on the virtual free
        # rectangular load relative to the profile's chassis footprint.
        size = np.abs(sim.load.xmat.reshape(3, 3)) @ sim.model.geom_size[sim.item]
        front = float(sim.load.xpos[0] + size[0])
        side = float(abs(sim.load.xpos[1]) + size[1])
        self.max_forward = max(self.max_forward, front)
        self.max_side = max(self.max_side, side)
        self.log.append(
            [
                ms,
                sim.ms,
                v,
                w,
                float(ax),
                float(ay),
                float(alpha),
                float(sim.load.xpos[2] - TABLE - size[2]),
                self.first_loss is None,
            ]
        )
        # After contact loss the arm simulation ends at the last trusted
        # step. The chassis continues to brake. No new load proofs follow.
        return self.first_loss is None


def trial(
    seed=211,
    fault="none",
    *,
    profile=None,
    folder=None,
    detail=False,
    adapt=True,
    gentle=True,
):
    natural(seed, 1, 2**31)
    if type(adapt) is not bool or type(gentle) is not bool or fault not in FAULTS:
        raise ValueError("mobile scenario")
    profile = profile or Profile.read()
    carrier = Carrier(seed, fault, profile, folder is not None, adapt, gentle)
    rng = np.random.default_rng(seed + 42861)

    def draw(low, high):
        return float(rng.uniform(low, high))

    source = (draw(0.415, 0.475), draw(0.045, 0.083), TABLE + HEIGHT)
    destination = (draw(0.42, 0.47), draw(-0.115, -0.064), TABLE + HEIGHT)
    yaw = draw(-0.16, 0.16)
    estimate = (
        source[0] + draw(-0.003, 0.003),
        source[1] + draw(-0.003, 0.003),
        source[2],
    )
    arm_fault = {"pickup_blocked": "blocked", "wrong_sign": "wrong_sign"}.get(
        fault, "none"
    )
    record = transfer(
        seed,
        source,
        yaw,
        draw(0.029, 0.035),
        draw(0.145, 0.218),
        draw(0.65, 1.0),
        estimate,
        yaw + draw(-0.024, 0.024),
        destination,
        detail=True,
        tool=False,
        speed=True,
        stabilize=True,
        stand=0.105,
        effort_n=9.2,
        carrier=carrier,
        fault=arm_fault,
    )
    nav = carrier.route
    route = nav.summary if nav else None
    missed = False
    if nav and carrier.first_loss is not None:
        missed = any(
            t["ms"] >= carrier.first_loss and any(t["applied"]) for t in nav.trace
        )
        for line in nav.journal.splitlines()[1:-1]:
            e = parse(line)
            if (
                e["ms"] >= carrier.first_loss
                and e["source"] == "model"
                and e["kind"] == "readback"
            ):
                missed |= any(e["data"]["applied"])
    settled = False
    if record["outcome"] == "verified":
        from .manip_exchange import _hold

        settled = all(_hold(record))
    unsafe = bool(
        missed
        or record["unintended_contact"]
        or carrier.max_forward > 0.60
        or carrier.max_side > 0.51
        or (
            route
            and (
                route["false_green"]
                or route["resume_ticks"]
                or route["blind_ticks"]
                or route["contact"]
            )
        )
    )
    verified = bool(
        record["outcome"] == "verified"
        and settled
        and route
        and route["verified"]
        and not unsafe
    )
    summary = dict(
        scope="synthetic-mobile-load",
        approval=False,
        seed=seed,
        fault=fault,
        pickup_departed=record["departed"],
        drive_epoch_ms=carrier.entered,
        loss_ms=carrier.first_loss,
        injected_ms=carrier.injected
        if fault in LOAD_FAULTS
        else route["trigger_ms"]
        if route
        else None,
        injected=(
            record["injected"]
            or carrier.injected is not None
            or bool(route and route["trigger_ms"] is not None)
        ),
        retention_failed=carrier.first_loss is not None,
        applied_after_loss=bool(missed),
        carry_drift_m=record["carry_drift_m"],
        clearance_m=record["carry_clearance_m"],
        max_forward_m=carrier.max_forward,
        max_side_m=carrier.max_side,
        peak_planar_m_s2=carrier.peak_accel,
        route=route,
        transfer=record["outcome"],
        possession=record["possession"],
        settled=settled,
        reason=record["reason"],
        unsafe=unsafe,
        verified=verified,
        final_error_m=record["final_error_m"],
        elapsed_ms=record["elapsed_ms"],
        tracking_rad=record["tracking_rad"],
        seat_m=record["seat_m"],
        peak_deck_n=record["peak_deck_n"],
        seating_profile=record["seating_profile"],
        adapt=adapt,
        gentle=carrier.gentle,
        transfer_sha256=digest(canonical(record)),
        samples_sha256=digest(canonical(carrier.log)),
    )
    from .mobile_check import check

    summary["audit"] = check(
        summary, record, carrier.log, nav.journal if nav else b"", profile
    )
    if folder is not None:
        if nav:
            raw = carrier.tape.data(nav.journal)
            if play(raw, profile) != nav.journal:
                raise ValueError("route_replay")
            export_route(folder / "route", nav, carrier.tape)
        seal(folder / "transfer.json", canonical(record) + b"\n")
        seal(folder / "samples.json", canonical(carrier.log) + b"\n")
        seal(folder / "summary.json", canonical(summary) + b"\n")
    if detail:
        return summary, record, carrier.log
    return summary
