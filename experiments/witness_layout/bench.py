"""Time paired marker layouts, with every chosen transform and pose checked."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from active_grasp.summary import estimate
from grip_recourse.bench import timed, describe
from optical_release import reader as R
from pose_runtime import rotation as U
from release_reference import bench as prior
from rover_replay.records import canonical, digest

from . import trial as T, observer as H, fixture as F, single

KEYS = ("nominal", "both")
METHODS = (
    "raw",
    "independent",
    *H.EXTRA,
    "prefix_independent",
    "prefix_adaptive",
    "maps_independent",
)


def call(inputs, centers, method, banks):
    stem, _, policy = method.partition("_")
    if stem in banks:
        return single.observe(inputs, centers, policy, banks[stem])
    reader = H.Review(*inputs, centers=centers)
    decision = reader.decide(method)
    return dict(
        method=method,
        decision=decision,
        frames=reader.frames,
        solves=len(reader.frames),
    )


def validate(observed, reference, method):
    if "_" in method:
        single.verify(observed, reference)
    else:
        prior.verify(observed["decision"], observed["frames"], reference, method)


def summarize(values):
    ref = np.asarray(values["independent"])
    result = {}
    for method, v in values.items():
        rows = np.asarray(v)
        dt = rows[:, :2] - ref[:, :2]
        result[method] = dict(
            **describe(rows[:, :2]),
            calls=int(rows[:, 2].sum()),
            accepted=int(rows[:, 3].sum()),
            minus_independent={
                k: estimate(dt[:, i], percent=False)
                for i, k in enumerate(("cpu_ms", "wall_ms"))
            },
        )
    return result


def timing(rows, b, pilot, profile, layout):
    banks = dict(prefix=U.Bank.build(False), maps=U.Bank.build(True))
    records = {k: {name: {m: [] for m in METHODS} for name in F.LAYOUTS} for k in KEYS}
    indices = []
    for row in rows:
        if not row["observed"]["native"]:
            continue
        i = row["index"]
        item = T.scene("matched", i, pilot)
        plan, choice, views = T.O.approach(item, b)
        run = T.I.launch(item, choice.release)
        obs = T.prior.T.follow(run, item.seed)
        eyes = views[0]["cameras"]
        z = T.rays.expose(run.sim, obs.window, eyes, item.seed, item.style)
        read = row["measurements"][T.RAW]
        if digest(z.astype("<f4", copy=False).tobytes()) != read["depth"] or canonical(
            plan
        ) != canonical(row["plan"]):
            raise ValueError("changed receiving window")
        snapshot = obs.window[-1][1]
        layers = [T.F.layer(run.sim, snapshot, c) for c in eyes]
        joints = T.F.encoders(run.sim, snapshot, item.seed)
        order = KEYS[::-1] if len(indices) % 2 else KEYS
        for k, cameras, q, renders in F.windows(
            eyes, layers, joints, z, item.seed, layout, keys=order
        ):
            names = F.LAYOUTS[::-1] if (len(indices) + KEYS.index(k)) % 2 else F.LAYOUTS
            for name in names:
                images, _ = renders[name]
                centers = layout[name]
                ref = row["observed"][name][k]
                if T.prior.sensor_key(cameras, images, q) != ref["sensors"]:
                    raise ValueError("changed reference exposure")
                inputs = (
                    cameras,
                    z,
                    read["slides"],
                    images,
                    q,
                    plan["marker_mm"],
                    profile,
                )
                if not indices:
                    for m in METHODS:
                        validate(call(inputs, centers, m, banks), ref["review"], m)
                shift = (len(indices) + KEYS.index(k) + F.LAYOUTS.index(name)) % len(
                    METHODS
                )
                for method in METHODS[shift:] + METHODS[:shift]:
                    observation, dt = timed(
                        lambda: call(inputs, centers, method, banks)
                    )
                    validate(observation, ref["review"], method)
                    accepted = observation["decision"]["reason"] == "accepted"
                    records[k][name][method].append(
                        [*dt, observation["solves"], int(accepted)]
                    )
        indices.append(i)
        if len(indices) == (3 if pilot else 18):
            break
    if not indices:
        raise ValueError("no paired windows")
    return dict(
        indices=indices,
        times={
            k: {name: summarize(v) for name, v in layouts.items()}
            for k, layouts in records.items()
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    b = T.O.E.Readers.load()
    profile = T.A.Profile.issued()
    layout, key = T.layouts()
    rows, archive = T.load(a.root, "matched", b, a.pilot, profile, key)
    result = dict(
        format="witness-placement-timing-v1",
        scope="synthetic",
        approval=False,
        pilot=a.pilot,
        archive=archive,
        bench=digest(Path(__file__).read_bytes()),
        **timing(rows, b, a.pilot, profile, layout),
    )
    print(R.save(a.output, canonical(result) + b"\n", False), result["indices"])


if __name__ == "__main__":
    main()
