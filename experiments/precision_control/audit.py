"""Rebuild the decision prefixes and score the measured traces independently."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from camera_tracking import audit as prior, policy, score as camera_score
from corridor_study import score as fixed
from rover_replay import local_motion
from rover_replay.records import canonical, digest
from trajectory_study import route
from visual_motion import imu, scene

from . import reader, simulate
from .simulate import CLOCK, S

EARLY = 50
NATIVE = ("incumbent", "targeted_native")
COUNTS = (*fixed.COUNTS, "held_after_start", "missed", "late", "tilt_hold")
METRICS = (
    *fixed.METRICS,
    "end_speed_mps",
    "end_turn_radps",
    "pose_5_m",
    "pose_8_2_m",
    "mean_first_m",
    "mean_later_m",
    "track_5_m",
    "map_decisions_m",
    "map_end_m",
)


def replay(goal, held, *, commands, motion, estimate):
    """Re-create every offer using the recorded estimator outputs, without plant state."""
    if (goal is None) != (held == 0):
        raise ValueError("inconsistent departure")
    end = S.TICKS if held is None else held
    planned = np.zeros_like(commands)
    offered = []
    forecasts = []
    for at in range(0, route.MOVING, route.INTERVALS):
        tick = at * S.BLOCK
        if tick >= end:
            break
        # Recompute completed means directly from the raw 20 ms actuator log.
        past = commands[:tick].reshape(at, S.BLOCK, 2).mean(1).astype("f4")
        choice = policy.decision(
            "identified",
            goal.target(at, estimate[at].copy()),
            past,
            motion[:at].copy(),
            offered[-1] if offered else None,
        )
        offered.append(choice.requests)
        forecasts.append(choice.predicted)
        demand = np.repeat(choice.requests[: route.INTERVALS], S.BLOCK, axis=0)
        count = min(end - tick, len(demand))
        planned[tick : tick + count] = demand[:count]

    if not np.array_equal(planned, commands):
        raise ValueError("actual requests differ from the prefix replay")
    return offered, forecasts


def confirm_sensor(arm, x, declined, lost, views):
    """Check delivery and rebuild the common velocity and yaw sources from raw inputs."""
    required = np.array(
        [
            not declined and reader.scheduled(arm, i) and i not in lost
            for i in range(CLOCK)
        ]
    )
    if (
        not np.array_equal(x["received"], required)
        or (views == scene.identify([])) == bool(required.any())
        or len(bytes.fromhex(views)) != 32
    ):
        raise ValueError("unexpected camera schedule or image receipt")
    positions = x["estimate"]
    origin = positions[0]
    if declined:
        if x["motion"].any() or not (positions == origin).all():
            raise ValueError("motion observation on a declined request")
        return
    native = arm in NATIVE
    if native:
        recovered = camera_score.recover(x, origin)
        if not np.allclose(recovered, positions, rtol=0, atol=1e-10):
            raise ValueError("native velocity and integrated pose differ")
    attitude = imu.Attitude(x["up"])
    local = local_motion.Reader("none") if not native else None
    yaw = 0.0
    for i, step in enumerate(x["motion"]):
        begin = i * S.BLOCK
        end = begin + S.BLOCK
        turn = attitude.advance(x["gyro"][begin : end + 1])
        omega = float(np.float32(turn.angle / 0.1))
        yaw += 0.1 * omega
        if step[2] != omega or abs(positions[i + 1, 2] - origin[2] - yaw) > 1e-10:
            raise ValueError("different gyro or hidden heading observation")
        if local is None:
            continue
        u = tuple(x["commands"][begin:end].mean(0).astype("f4").tolist())
        item = local.feed(u, (), omega)
        expected = np.array([item.forward, item.lateral], "f4")
        if not np.array_equal(expected, step[:2]):
            raise ValueError("different shared velocity input")
        if arm == "local" and not np.array_equal(
            S.world(origin, item.pose), positions[i + 1]
        ):
            raise ValueError("local pose received an external correction")


def pose_diagnostics(x, calls):
    if not calls:
        return {
            key: None
            for key in METRICS
            if key not in fixed.METRICS and not key.startswith("end_")
        }
    estimate = x["estimate"]
    actual = x["poses"][:: S.BLOCK]
    # Separate drift within the launch frame from effects of the perturbed fix.
    local_estimate = route.local(estimate, estimate[0])
    local_actual = route.local(actual, actual[0])
    drift = np.linalg.norm((local_estimate - local_actual)[:, :2], axis=1)
    map_error = np.linalg.norm((estimate - actual)[:, :2], axis=1)
    track = x["intended"][EARLY * S.BLOCK, :2] - actual[EARLY, :2]
    return dict(
        pose_5_m=float(drift[EARLY]),
        pose_8_2_m=float(drift[-1]),
        mean_first_m=float(drift[1 : EARLY + 1].mean()),
        mean_later_m=float(drift[EARLY + 1 :].mean()),
        track_5_m=float(np.linalg.norm(track)),
        map_decisions_m=float(
            map_error[: calls * route.INTERVALS : route.INTERVALS].mean()
        ),
        map_end_m=float(map_error[-1]),
    )


def measure(c, settings, row, arm, x):
    entry = row["arms"][arm]
    law = entry["summary"]
    z = fixed.recompute(entry, x, c.route, settings)
    target = prior.reference(c.route, law, settings.taper)
    held = law["first_hold"]
    plans, forecasts = replay(
        target, held, commands=x["commands"], motion=x["motion"], estimate=x["estimate"]
    )
    calls = len(plans)
    if (
        law["original"]["decisions"] != calls
        or scene.identify(plans) != x["offers"].tobytes().hex()
        or scene.identify(forecasts) != x["predictions"].tobytes().hex()
    ):
        raise ValueError("different candidate plan or forecast")
    trip = law["impact"]
    first = trip["first_ms"]
    seen = trip["observed_ms"]
    # A later tilt or a contact during the coast still counts as a hold.
    return dict(
        **z,
        held_after_start=held is not None and held > 0,
        missed=first is not None and seen is None,
        late=seen is not None and seen > first,
        tilt_hold=law["hold_reason"] == "tilt",
        reason=law["hold_reason"],
        hold_ms=None if held is None else 20 * held,
        first_ms=first,
        observed_ms=seen,
        peak_n=trip["peak_n"],
        geometry=trip["geometry"],
        calls=calls,
        delivered=int(x["received"].sum()),
        supported=int(x["supported"].sum()),
        end_speed_mps=law["original"]["end_speed_mps"],
        end_turn_radps=law["original"]["end_turn_radps"],
        **pose_diagnostics(x, calls),
    )


def survey(config, bank, row, raw, arms):
    """Recover the parked survey for all policies before evaluating motion."""
    idx = row["index"]
    part = "combined" if config["part"] == "repeat" else config["part"]
    c, opt, start, noise = simulate.scenario(config["seed"], part, idx, bank)
    if (
        row["first"] != digest(start.image.tobytes())
        or row["reference"] != asdict(c.route)
        or row["optics"] != asdict(opt.exposure)
        or row["texture"] != opt.seed
        or row["lost"] != list(opt.lost)
        or row["perturbations"] != scene.identify(noise)
        or set(row["arms"]) != set(arms)
        or set(row["views"]) != set(arms)
    ):
        raise ValueError("different paired course, image or noise source")
    plan = start.proposal
    knots = list(plan.knots) if plan.knots is not None else None
    for j, arm in enumerate(arms):
        x = {k: arr[j] for k, arr in raw.items()}
        law = row["arms"][arm]["summary"]
        if (
            not np.array_equal(x["poses"][0] + c.poses[0], start.pose)
            or not np.array_equal(x["estimate"][0], start.pose)
            or law["declined"] != plan.held
            or law["knots_m"] != knots
            or law["clearance_m"] != plan.chosen_gap
            or law["coverage"] != plan.support
            or law["raised_cells"] != plan.raised
            or law["rerouted"] != plan.changed
            or (plan.held and law["hold_reason"] != plan.reason)
        ):
            raise ValueError("different departure survey")
    return c, digest(canonical([row["reference"], row["perturbations"]]))


def trial(config, bank, row, raw):
    """Validate all six physical histories for one original requested course."""
    c, origin = survey(config, bank, row, raw, reader.ARMS)
    table = {}
    for j, arm in enumerate(reader.ARMS):
        x = {k: arr[j] for k, arr in raw.items()}
        declined = row["arms"][arm]["summary"]["declined"]
        confirm_sensor(arm, x, declined, row["lost"], row["views"][arm])
        table[arm] = measure(c, bank.settings, row, arm, x)
    if config["part"] == "blind" and any(
        row["arms"][arm] != row["arms"]["local"] for arm in reader.SPARSE
    ):
        raise ValueError("blind correction without camera evidence")
    # The local control cannot depend on moving images. Its fingerprint includes
    # every simulated joint state, request, decision, forecast, outcome and target.
    control = digest(canonical([row["first"], row["arms"]["local"]]))
    return table, origin, control
