"""Measure time resolution and contact-law sensitivity under identical requests."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import mujoco as mj
import numpy as np

from rover_replay.records import canonical, seal
from .run import Rig, Scene
from .scene import Contact, Patch
from .snapshot import REVISION


def scenarios():
    curb = Patch(1.2, 0.47, 0.075, 0.18, 0.25, 0.72)
    return {
        "straight": (Scene(), (0.52, 0.52)),
        "reverse": (Scene(), (-0.6, -0.6)),
        "pivot": (Scene(), (-0.42, 0.42)),
        "arc": (Scene(), (0.30, 0.75)),
        "payload": (Scene(payload_kg=11, payload_xy=(0.18, -0.10)), (0.68, 0.26)),
        "loose": (Scene(grip=0.23), (-0.28, 0.60)),
        "curb_linked": (Scene(patches=(curb,)), (0.50, 0.50)),
        "curb_free": (Scene(patches=(curb,), linkage=False), (0.50, 0.50)),
        "staggered": (
            Scene(patches=(curb, Patch(1.8, -0.44, 0.055, 0.15, 0.25, 0.60))),
            (0.6, 0.6),
        ),
    }


def difference(a, b):
    if not np.array_equal(a.commands, b.commands):
        raise ValueError("different requests")
    delta = (a.pose - a.pose[0]) - (b.pose - b.pose[0])
    return dict(
        max_m=float(np.max(np.linalg.norm(delta[:, :2], axis=1))),
        max_rad=float(np.max(np.abs(delta[:, 2]))),
        max_tilt_deg=float(np.degrees(np.max(np.abs(a.tilt - b.tilt)))),
    )


def characterize(scene, trace):
    load = trace.normal[60:250].sum(1)
    result = trace.summary()
    result["mean_normal_n"] = float(load.mean())
    result["relative_load_std"] = float(load.std() / load.mean())
    result["height_excursion_mm"] = float(np.ptp(trace.qpos[60:250, 2]) * 1000)
    result["scene"] = asdict(scene)
    return result


REGIMES = {
    "baseline": {},
    "alternative": {"contact": Contact(0.045, 0.34, 0.34, 0.075)},
    "sphere": {"wheel": "sphere"},
    "stiff": {"contact": Contact(0.012, 0.92, 0.97, 1.0)},
}


def study():
    result = {}
    for name, (scene, u) in scenarios().items():
        requests = np.array([u] * 280 + [(0, 0)] * 70, dtype=float)
        case = {}
        main = None
        for key, settings in REGIMES.items():
            s = replace(scene, **settings)
            traces = {}
            rows = {}
            for dt in (1, 2, 4):
                current = replace(s, step_ms=dt)
                a = Rig(current).run(requests)
                traces[dt] = a
                info = characterize(current, a)
                info["against_1ms"] = difference(a, traces[1])
                rows[str(dt)] = info
            if main is None:
                main = traces[2]
            case[key] = dict(by_ms=rows, against_default=difference(traces[2], main))
        result[name] = dict(request_mps=u, regimes=case)
    return dict(
        scope="synthetic-solver-sensitivity",
        source=REVISION,
        simulator=mj.mj_versionString(),
        cases=result,
        command_ticks=280,
        zero_request_ticks=70,
        tick_ms=20,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    raw = canonical(study()) + b"\n"
    if a.verify:
        if a.output.read_bytes() != raw:
            raise ValueError("convergence study mismatch")
    else:
        seal(a.output, raw)
    print(f"{len(scenarios()) * len(REGIMES) * 3} simulations")


if __name__ == "__main__":
    main()
