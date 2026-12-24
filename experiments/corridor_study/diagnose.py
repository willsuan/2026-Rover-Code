"""Post hoc diagnosis of refused requests and incomplete drives.

Replay only the already-recorded demands. Record load on a tire touching
a raised patch at 20 ms endpoints. No result feeds back into a planner.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import mujoco as mj

from rover_dynamics.episodes import HISTORY
from rover_dynamics.run import Motor, Rig, PERIOD_MS
from rover_replay.records import canonical, digest, seal
from trajectory_study import trials
from . import panel, models

ARM = "learned"


def patch_contacts(rig, patches):
    d = rig.data
    result = set()
    force = np.empty(6)
    for k, (a, b) in enumerate(d.contact.geom):
        if a in patches and b in rig.tires:
            a, b = b, a
        if a not in rig.tires or b not in patches:
            continue
        mj.mj_contactForce(rig.model, d, k, force)
        if force[0] > 1:
            result.add((rig.model.geom(a).name, rig.model.geom(b).name))
    return result


def inspect(course, commands, reference):
    rig = Rig(course.ground, Motor(**course.motor))
    for _ in range(HISTORY):
        start = rig.tick(0.0, 0.0)
    patches = {
        rig.model.geom(f"patch_{i}").id for i in range(len(course.ground.patches))
    }
    measured = [start.pose]
    touches = []
    for t, u in enumerate(commands, 1):
        state = rig.tick(*map(float, u))
        measured.append(state.pose)
        hit = patch_contacts(rig, patches)
        if hit:
            touches.append((t, hit))
    x = np.stack(measured)
    x[:, 2] = np.unwrap(x[:, 2])
    if not np.array_equal(x, reference):
        raise ValueError("replayed path changed")
    coarse = commands[::5]
    return dict(
        first_ms=touches[0][0] * PERIOD_MS if touches else None,
        last_ms=touches[-1][0] * PERIOD_MS if touches else None,
        ticks=len(touches),
        parts=sorted(set(pair for _, pairs in touches for pair in pairs)),
        saturated=int((np.max(abs(coarse), axis=1) >= 0.95 - 1e-6).sum()),
    )


def count(row):
    def value(k):
        return row["arms"][k]["summary"]

    candidate = value(ARM)
    if candidate["no_contact_success"]:
        return None
    decline = candidate["declined"]
    other = [
        key for key in models.ARMS if key != ARM and value(key)["no_contact_success"]
    ]
    return dict(
        index=row["index"],
        declined=decline,
        held=candidate["hold_reason"],
        conflict=row["goal_margin_m"] is not None and row["goal_margin_m"] <= 0,
        successful=other,
        rerouted=candidate["rerouted"],
        end_m=candidate["end_m"],
        yaw_rad=candidate["end_yaw_rad"],
        stable=candidate["original"]["settled"],
    )


def run(root, out, *, verify=False):
    result = {}
    for part in panel.SIZES:
        recipe, chunks, key = panel.inventory(root, part)
        rows = []
        for block in chunks:
            raw = panel.load(root / part, block)
            for i, row in enumerate(block["rows"]):
                miss = count(row)
                if miss is None:
                    continue
                # For a refusal, use the closest matched control that
                # succeeded as a witness. This is a hindsight diagnostic.
                k = ARM
                if miss["declined"]:
                    k = next(
                        (
                            v
                            for v in ("rolling", "previous", *models.ARMS)
                            if v in miss["successful"]
                        ),
                        None,
                    )
                if k is not None:
                    course = trials.course(recipe["seed"], part, row["index"])
                    j = list(models.ARMS).index(k)
                    miss.update(
                        replay=k,
                        patch=inspect(
                            course, raw["commands"][i, j], raw["poses"][i, j]
                        ),
                    )
                rows.append(miss)
        result[part] = dict(identity=key, n=recipe["groups"], misses=rows)
    raw = (
        canonical(
            dict(
                format="requested-drive-diagnosis-1",
                scope="synthetic",
                code=digest(Path(__file__).read_bytes()),
                parts=result,
            )
        )
        + b"\n"
    )
    if verify:
        if out.read_bytes() != raw:
            raise ValueError("diagnosis changed")
    else:
        seal(out, raw)
    return digest(raw)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args())))
