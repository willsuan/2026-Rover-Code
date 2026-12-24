"""Rebuild all candidate requests using just the measurements available at each tick."""

from __future__ import annotations

from pathlib import Path
import argparse
import numpy as np

from corridor_study import paths
from rover_replay.records import canonical, digest, seal
from trajectory_study import route
from visual_motion import imu, online, profile, scene, fusion
from . import archive as A, policy as Q, simulate as S


def reference(request, law, taper):
    if law["declined"]:
        return None
    if not law["rerouted"]:
        return request
    curve = paths.geometry(request, np.array([law["knots_m"]]))
    return paths.schedule(curve, 0, taper=taper)


def replay(
    method,
    goal,
    initial,
    *,
    gyro,
    up,
    commands,
    images,
    quality,
    observed,
    external,
    held,
    network=None,
):
    """The caller supplies poses only to the named external control."""
    if (external is not None) != (method == "fix"):
        raise ValueError("privileged pose channel")
    if (goal is None) != (held == 0) or (network is not None) != (method in Q.NEURAL):
        raise ValueError("preflight or predictor")
    if method not in Q.OPTICAL and (images.any() or quality.any()):
        raise ValueError("unexpected camera observations")
    attitude = imu.Attitude(up)
    gate = profile.load()[0]
    reader = online.Reader("none", fusion.PRIMARY, gate)
    velocity = np.zeros_like(observed)
    act = np.zeros((route.LENGTH, 2), "f4")
    feedback = np.zeros((S.COUNT, 3))
    pose = initial
    pending = np.zeros_like(commands)
    offers = []
    predictions = []
    end = S.TICKS if held is None else held
    for at in range(route.LENGTH):
        start = at * S.BLOCK
        if at < route.MOVING and at % route.INTERVALS == 0 and start < end:
            n = at // route.INTERVALS
            measured = pose if external is None else external[n]
            feedback[n] = measured
            slot = Q.decision(
                method,
                goal.target(at, measured),
                act[:at],
                velocity[:at],
                offers[-1] if offers else None,
                network,
            )
            offers.append(slot.requests)
            if slot.predicted is not None:
                predictions.append(slot.predicted)
            u = np.repeat(slot.requests[: route.INTERVALS], S.BLOCK, axis=0)
            count = min(len(u), end - start)
            pending[start : start + count] = u[:count]
        stop = start + S.BLOCK
        if not np.array_equal(commands[start:stop], pending[start:stop]):
            raise ValueError("applied requests disagree")
        act[at] = commands[start:stop].mean(0)
        delta = attitude.advance(gyro[start : stop + 1])
        yaw = float(np.float32(delta.angle / 0.1))
        step = reader.feed(
            at + 1, tuple(act[at].tolist()), (), yaw, images[at], quality[at]
        )
        velocity[at] = (*step.velocity, step.yaw_rate)
        if not np.array_equal(velocity[at], observed[at]):
            raise ValueError("different observed velocities")
        pose = S.world(initial, step.pose)
    return feedback, offers, predictions


def inspect(method, row, x, model, taper):
    law = row["arms"][method]["summary"]
    goal = reference(route.Route(**row["reference"]), law, taper)
    received = x["feedback"]
    measured, plans, forecasts = replay(
        method,
        goal,
        received[0],
        gyro=x["gyro"],
        up=x["up"],
        commands=x["commands"],
        images=x["images"],
        quality=x["quality"],
        observed=x["motion"],
        external=received if method == "fix" else None,
        held=law["first_hold"],
        network=model,
    )
    if (
        not np.array_equal(measured, received)
        or law["original"]["decisions"] != len(plans)
        or x["offers"].tobytes().hex() != scene.identify(plans)
        or x["predictions"].tobytes().hex() != scene.identify(forecasts)
    ):
        raise ValueError("prior history or candidate plan differs")
    return len(plans), len(forecasts)


def check(root, parts, methods, response, *, pilot=False):
    net, identity = A.load(response, pilot) if response else (None, None)
    reports = {}
    for method in methods:
        reports[method] = {}
        for part in parts:
            repo = A.source(root, part, method, pilot=pilot)
            learned = method in Q.NEURAL
            if repo.recipe["response"] != (identity if learned else None):
                raise ValueError("predictor differs from the recording")
            taper = repo.recipe["settings"]["taper"]
            totals = []
            for row, raw in repo.read():
                x = {k: v[0] for k, v in raw.items()}
                totals.append(inspect(method, row, x, net if learned else None, taper))
            count, predictive = map(int, np.sum(totals, axis=0))
            key = repo.inventory()[1]
            reports[method][part] = dict(
                archive=key,
                drives=len(totals),
                observations=route.LENGTH * len(totals),
                decisions=count,
                forecast_plans=predictive,
            )
            print(method, part, count, predictive, flush=True)
    return (
        canonical(
            dict(
                format="camera-actions-1",
                scope="synthetic",
                pilot=pilot,
                code=digest(Path(__file__).read_bytes()),
                reports=reports,
            )
        )
        + b"\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--parts", nargs="+", choices=S.SIZES, default=list(S.SIZES))
    p.add_argument("--methods", nargs="+", choices=Q.ARMS, default=list(Q.ARMS))
    p.add_argument(
        "--response", type=Path, nargs=3, metavar=("SAMPLES", "WEIGHTS", "SELECTION")
    )
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if (
        len(set(a.methods)) != len(a.methods)
        or len(set(a.parts)) != len(a.parts)
        or bool(a.response) != bool(set(a.methods) & set(Q.NEURAL))
    ):
        p.error("distinct conditions and a model for learned controllers only")
    raw = check(a.root, a.parts, a.methods, a.response, pilot=a.pilot)
    if a.verify:
        if raw != a.out.read_bytes():
            raise ValueError("different decision audit")
    else:
        seal(a.out, raw)
    print(digest(raw))


if __name__ == "__main__":
    main()
