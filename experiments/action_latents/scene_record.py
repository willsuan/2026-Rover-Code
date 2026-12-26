"""Recover the articulated history of individual, preselected development scenes.

Only sensor and outcome arrays from this exact solver replay may be combined
with the stored forecasts. Auxiliary graphics never replace an exposure.
"""

from __future__ import annotations
import argparse
from base64 import b64encode
from pathlib import Path

import mujoco as mj
import numpy as np

from contact_study import replay, scenarios
from rover_dynamics.articulation import fixture, poses
from rover_replay.records import canonical, digest, natural
from . import capture, corpus

SCENES = (168, 15, 111, 0, 36)
DT = 20


def contact(rig, state, control, trace, i):
    """Recheck the exact winning contact solve and recover its point in space."""
    take = np.flatnonzero(trace.force[i].ravel() > replay.THRESHOLD_N)
    if not len(take):
        return None
    j, k = divmod(int(take[0]), replay.PER_TICK)
    model = rig.model
    data = mj.MjData(model)
    mj.mj_setState(model, data, state, mj.mjtState.mjSTATE_INTEGRATION)
    mj.mj_forward(model, data)
    for tick in range(j + 1):
        data.ctrl[:6] = control[tick]
        for s in range(k + 1 if tick == j else replay.PER_TICK):
            if s < replay.STEPS:
                mj.mj_step(model, data)
            else:
                mj.mj_forward(model, data)
    if data.warning.number.any():
        raise ValueError("unexpected solver warning")
    vec = np.empty(6)
    for n in range(data.ncon):
        x, y = map(int, data.contact[n].geom)
        if x in rig.tires or y in rig.tires:
            continue
        part = x if model.geom_bodyid[x] else y
        mj.mj_contactForce(model, data, n, vec)
        if part == trace.part[i, j, k] and abs(vec[0] - trace.force[i, j, k]) <= 1.0e-8:
            geom = model.geom(part)
            return dict(
                ms=DT * j + 2 * k,
                n=float(vec[0]),
                part=geom.name or model.body(int(geom.bodyid[0])).name,
                point=data.contact[n].pos.tolist(),
            )
    raise ValueError("could not reproduce the first strike")


def source_row(root, index):
    natural(index, 0, capture.COUNTS["dev"] - 1)
    cfg, blocks, source = corpus.catalog(root, "dev")
    if cfg["groups"] <= index:
        raise ValueError("missing start")
    block = blocks[index // corpus.SHARD]
    saved = corpus.read(root, "dev", block)
    return (
        source,
        block["sha256"],
        {k: x[index - block["first"]] for k, x in saved.items()},
    )


def same(actual, expected):
    if set(actual) != set(expected):
        raise ValueError("incomplete simulation")
    changed = [
        k
        for k, x in actual.items()
        if x.shape != expected[k].shape
        or x.dtype != expected[k].dtype
        or x.tobytes() != expected[k].tobytes()
    ]
    if changed:
        raise ValueError("replay changed fields " + ", ".join(changed))


def pixels(array):
    if array.dtype != np.uint8 or array.shape[-1] != 3:
        raise ValueError("RGB frames")
    return b64encode(array.tobytes()).decode("ascii")


def recreate(index, *, native=True):
    case = scenarios.scenario(capture.SEED, "dev", index)
    surface = capture.Surface.draw(case.image_seed)
    rig, snap, obs = capture.history(case, surface)
    full = replay.roll(rig, snap, case.plans, native=native)
    result = capture.after(rig, case, surface, full)
    capture.Example(obs, result).check()
    controls = replay.servos(rig, case.plans)
    if not np.all(full.qpos[:, 0] == full.qpos[:1, 0]):
        raise ValueError("different starts")
    options = []
    for i, q in enumerate(full.qpos):
        impact = contact(rig, snap.state, controls[i], full, i)
        if int(result["first_ms"][i]) != (65535 if impact is None else impact["ms"]):
            raise ValueError("contact time")
        options.append(
            dict(
                slot=i,
                commands=obs["plans"][i].tolist(),
                poses=poses(rig.model, q),
                path=result["path"][i].tolist(),
                slip=result["slip"][i].tolist(),
                tilt=result["tilt"][i].tolist(),
                contact=impact,
                peak=float(result["peak"][i]),
                measured=pixels(result["future"][i]),
            )
        )
    scene = dict(
        index=index,
        clock_ms=DT,
        origin=full.pose[0, 0].tolist(),
        fixture=fixture(rig.model),
        camera=pixels(obs["video"]),
        options=options,
    )
    return scene, {**obs, **result}


def run(root, out, index, *, verify=False, native=True):
    source, block, saved = source_row(root, index)
    scene, arrays = recreate(index, native=native)
    same(arrays, saved)
    body = canonical(
        dict(
            format="restored-drives-1",
            simulation=True,
            part="dev",
            source=source,
            shard=block,
            solver=mj.mj_versionString(),
            **scene,
        )
    )
    corpus.write_once(out / f"start-{index}.json", body, verify)
    return digest(body)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--starts", type=int, nargs="+", default=list(SCENES))
    p.add_argument("--verify", action="store_true")
    p.add_argument("--serial-reference", action="store_true")
    a = p.parse_args()
    for n in a.starts:
        print(
            n,
            run(a.root, a.out, n, verify=a.verify, native=not a.serial_reference),
            flush=True,
        )


if __name__ == "__main__":
    main()
