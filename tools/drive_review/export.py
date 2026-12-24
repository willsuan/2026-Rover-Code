"""Export solver body transforms, contact solves and terminal evidence for offline review."""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from rover_dynamics.scene import Scene, Patch, Contact
from rover_dynamics.run import PERIOD_MS, Motor
from rover_dynamics.snapshot import WHEEL_BODIES
from rover_replay.records import digest, canonical, parse, natural, seal
from stop_replay import inputs
from stop_replay.recorder import Recorder, replay, THRESHOLD_N

ROOT = Path(__file__).resolve().parent
POST_SHA = "a56198cb475d4b26c262edc35a20665d410c8af88f80210a27a10b42edcf0d0b"
SHAPES = {
    int(mj.mjtGeom.mjGEOM_SPHERE): "sphere",
    int(mj.mjtGeom.mjGEOM_BOX): "box",
    int(mj.mjtGeom.mjGEOM_CAPSULE): "capsule",
    int(mj.mjtGeom.mjGEOM_CYLINDER): "cylinder",
}
ORDER = {
    88: ("region", "map_region"),
    43: ("region", "map_region"),
    134: ("region", "fixed"),
}


def read():
    raw = (ROOT / "post-cases.json").read_bytes()
    if digest(raw) != POST_SHA:
        raise ValueError("post tape changed")
    return parse(raw)["courses"]


def configuration(item):
    g = item["ground"]
    scene = Scene(
        **{
            **g,
            "payload_xy": tuple(g["payload_xy"]),
            "contact": Contact(**g["contact"]),
            "patches": tuple(Patch(**p) for p in g["patches"]),
        }
    )
    motor = Motor(**{k: tuple(v) for k, v in item["motor"].items()})
    return scene, motor


def expand(blocks):
    commands = np.empty((inputs.SAMPLES, 2))
    j = 0
    for stop, a, b in blocks:
        natural(stop, j + 1, len(commands))
        commands[j:stop] = (a, b)
        j = stop
    if (
        j != len(commands)
        or not np.isfinite(commands).all()
        or abs(commands).max() > 0.950001
    ):
        raise ValueError("incomplete or invalid commands")
    return commands


def fixture(model):
    parts = []
    for i in range(model.ngeom):
        g = model.geom(i)
        if g.name == "ground":
            continue
        body = int(g.bodyid[0])
        parts.append(
            dict(
                id=g.name or model.body(body).name,
                body=body - 1,
                kind=SHAPES[int(g.type[0])],
                size=g.size.tolist(),
                p=g.pos.tolist(),
                q=g.quat[[1, 2, 3, 0]].tolist(),
            )
        )
    names = [model.body(i).name for i in range(1, model.nbody)]
    if names[0] != "base_link" or len({p["id"] for p in parts}) != len(parts):
        raise ValueError("mechanism identity")
    return dict(names=names, parts=parts, mass=float(mj.mj_getTotalmass(model)))


def poses(model, qpos):
    # xquat uses scalar first. Save x,y,z,w for WebGL. Sign changes between
    # samples are benign when drawing shortest-arc interpolated rotations.
    d = mj.MjData(model)
    rows = np.empty((len(qpos), model.nbody - 1, 7))
    for f, angles in zip(rows, qpos):
        d.qpos[:] = angles
        mj.mj_kinematics(model, d)
        f[:, :3] = d.xpos[1:]
        f[:, 3:] = d.xquat[1:][:, [1, 2, 3, 0]]
    if np.min(abs((rows[1:, :, 3:] * rows[:-1, :, 3:]).sum(2))) < 0.70:
        raise ValueError("increase replay sample rate")
    return rows.reshape(len(rows), -1).round(6).tolist()


def impacts(model, contact):
    # Two solves can occur exactly on a shared tick boundary. Present the
    # strongest of the pair once. Preserve separate sampled evidence.
    table = {}
    times = contact.times
    for i, j in zip(*np.where(contact.peak > THRESHOLD_N)):
        t = int(times[i, j])
        n = float(contact.peak[i, j])
        if t not in table or table[t]["n"] < n:
            part = int(contact.ids[i, j])
            table[t] = dict(
                ms=t,
                n=n,
                point=contact.xyz[i, j].tolist(),
                part=model.geom(part).name or model.body(model.geom_bodyid[part]).name,
            )
    return list(table.values())


def package(model, log, key, name, route, *, post=None, alarm=None, cut=None):
    if log.key != key:
        raise ValueError(f"expected the original solver trajectory for {name}")
    z = log.trace
    t = len(z.commands)
    if t != inputs.SAMPLES or route.shape != (83, 2) or not np.isfinite(route).all():
        raise ValueError("review timeline")
    seconds = PERIOD_MS / 1000
    cumulative = np.r_[
        0, np.cumsum(np.linalg.norm(np.diff(z.pose[:, :2], axis=0), axis=1))
    ]
    trip = log.contact.describe(model)
    events = impacts(model, log.contact)
    if (events[0]["ms"] if events else None) != trip["first_ms"]:
        raise RuntimeError("changed first impact")
    endpoint = dict(
        maxSpeed=float(np.linalg.norm(z.twist[-10:, :2], axis=1).max()),
        maxYaw=float(abs(z.twist[-10:, 2]).max()),
        startLastWindowMs=int((t - 9) * PERIOD_MS),
        error=float(np.linalg.norm(z.pose[-1, :2] - route[-1])),
        travel=float(cumulative[-1]),
    )
    if post and bool(post["verdict"]["strike"]) != bool(events):
        raise RuntimeError("contact evidence disagrees")
    return dict(
        id=name,
        key=key,
        route=route.round(5).tolist(),
        # State rows include t=0 and the final pose. Demand and filtered
        # target rows start on their left boundary and last exactly one tick.
        poses=poses(model, z.qpos),
        motion=np.c_[z.twist, z.tilt, cumulative, z.pose[:, 2]].round(6).tolist(),
        loads=z.normal.round(3).tolist(),
        torque=z.torque.round(4).tolist(),
        requests=np.c_[z.commands, log.servo].round(6).tolist(),
        duration=round(t * seconds * 1000),
        contact=trip,
        impacts=events,
        endpoint=endpoint,
        alarm=alarm,
        cut=cut,
        hold=post["held"] * PERIOD_MS if post and post["held"] is not None else None,
        camera=(
            {k: post[k] for k in ("gap", "views", "receipts", "verdict")}
            if post
            else None
        ),
    )


def post_course(item):
    scene, motor = configuration(item)
    runs = []
    for name in ORDER[item["index"]]:
        branch = item["branches"][name]
        rig = Recorder(scene, motor)
        log = rig.simulate(expand(branch["actions"]))
        route = np.array(branch["route_mm"], dtype=float) * 0.001
        runs.append(package(rig.model, log, branch["key"], name, route, post=branch))
    return dict(
        index=item["index"],
        part=item["part"],
        seed=item["seed"],
        post=item["post"],
        fixture=fixture(rig.model),
        runs=runs,
    )


def stop_course():
    drive = inputs.load()
    model, base = replay(drive, 8200)
    alarms = drive.warnings(base.trace.pose)
    runs = []
    for name in ("reach_late", "reach", "linear", "linear_late", "original"):
        spec = drive.cases[name]
        ms = spec["cut_ms"]
        if name == "original":
            log = base
        else:
            model, log = replay(drive, ms)
        runs.append(
            package(
                model,
                log,
                spec["trajectory"],
                name,
                drive.reference[::5, :2],
                alarm=alarms.get(name.split("_")[0]),
                cut=None if name == "original" else ms,
            )
        )
    return dict(
        index=4,
        part="higher",
        seed=735821,
        post=None,
        fixture=fixture(model),
        runs=runs,
    )


def build():
    detour, brief, sliding = map(post_course, read())
    return dict(
        format="rover-view-1",
        solver=mj.mj_versionString(),
        sampleMs=PERIOD_MS,
        stepMs=2,
        thresholdN=THRESHOLD_N,
        wheels=WHEEL_BODIES,
        sources=[POST_SHA, inputs.SHA256],
        courses=[detour, brief, stop_course(), sliding],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    data = canonical(build()) + b"\n"
    if args.verify:
        if args.path.read_bytes() != data:
            raise ValueError("display data changed")
    else:
        seal(args.path, data)
    print(len(data), digest(data))


if __name__ == "__main__":
    main()
