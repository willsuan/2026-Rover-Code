"""Compare projected supports against independently placed MuJoCo geometry."""

from __future__ import annotations
import argparse
from pathlib import Path
import math

import mujoco as mj
import numpy as np

from rover_dynamics.run import SUSPENSION
from rover_dynamics.scene import compile_scene, Scene
from rover_replay import clearance as C
from rover_replay.records import digest, natural, seal, canonical
from post_approach import arrival, physical

SEED = 652239
COUNT = 32768
RULES = ("original", "support", "loose", "angle", "bias")
BIAS = 0.22
ERROR = {"loose": 0.10, "angle": 0.025, "bias": 0.025}


def projected(H, angles, noise):
    def corrected(k):
        delta = ERROR[k]
        q = np.array(angles) + delta * noise + (BIAS if k == "bias" else 0.0)
        return C.Articulation(tuple(map(float, q)), delta)

    return dict(
        support=C.Projection(H), **{k: C.Projection(H, corrected(k)) for k in ERROR}
    )


class Reference:
    def __init__(self, scene):
        self.model = compile_scene(scene)
        self.data = mj.MjData(self.model)
        self.mobile = np.flatnonzero(self.model.geom_bodyid != 0)
        self.indices = [self.model.joint(name).qposadr[0] for name in SUSPENSION]

    def actual(self, H, angles, xy):
        data = self.data
        mj.mju_mat2Quat(data.qpos[3:7], np.ascontiguousarray(H.ravel()))
        data.qpos[self.indices] = angles
        mj.mj_fwdPosition(self.model, data)
        centers = data.geom_xpos[self.mobile, :2] - xy
        axes = data.geom_xmat[self.mobile, :6].reshape(-1, 2, 3)
        return physical.closest(centers[None], axes[None], self.mobile, self.model)


def frame(roll, pitch):
    a, b = math.sin(roll), math.cos(roll)
    c, d = math.sin(pitch), math.cos(pitch)
    return np.array([[d, c * a, c * b], [0.0, b, -a], [-c, d * a, d * b]])


def samples(seed, n):
    rng = np.random.default_rng(seed)
    for i in range(n):
        if i % 8 == 0:
            H = np.eye(3)
        else:
            a = rng.uniform(0, math.tau)
            r = rng.uniform(0, 0.35)
            H = frame(r * math.cos(a), r * math.sin(a))
        angles = rng.uniform(-1, 1, 4)
        if i % 4 != 0:
            angles *= np.array([0.6109, 0.7854] * 2)
        else:
            angles *= 2.6
        distance = rng.uniform(0.0, 2.1) if i % 3 == 0 else rng.uniform(0.85, 1.8)
        bearing = (
            rng.uniform(-math.pi, math.pi) if i % 5 == 0 else rng.uniform(-0.5, 0.5)
        )
        xy = distance * np.array([math.cos(bearing), math.sin(bearing)])
        noise = rng.uniform(-1.0, 1.0, 4) if i % 7 else rng.choice([-1.0, 1.0], 4)
        yield H, angles, xy, noise


def check(seed, n, progress=None):
    natural(n, 1, 1000000)
    refs = [Reference(Scene())] + [
        Reference(Scene(payload_kg=24.0, payload_xy=(x, y)))
        for x in (-0.33, 0.33)
        for y in (-0.27, 0.27)
    ]
    rows = np.empty((len(RULES), n, 2))
    actual = np.empty((n, 2))
    for i, (H, a, p, noise) in enumerate(samples(seed, n)):
        g = refs[i % len(refs)].actual(H, a, p)
        actual[i] = [g.lo_m, g.hi_m]
        rows[0, i] = arrival.witnesses(p, H)
        projections = projected(H, a, noise)
        for j, k in enumerate(RULES[1:], 1):
            rows[j, i] = projections[k].bounds(p)
        if progress and (i + 1) % 4096 == 0:
            progress(f"{i + 1}/{n}")
    reports = {}
    for k, result in zip(RULES, rows, strict=True):
        narrow = result[:, 1] - result[:, 0]
        lo, hi = result.T
        valid = (lo <= actual[:, 0]) & (hi >= actual[:, 1])
        inconsistent = (lo > actual[:, 1]) | (hi < actual[:, 0])
        bad_near = (lo >= arrival.TOO_NEAR) & (actual[:, 1] < arrival.TOO_NEAR)
        bad_far = (hi <= arrival.TOO_FAR) & (actual[:, 0] > arrival.TOO_FAR)
        shown = lo >= arrival.TOO_NEAR
        key = int(np.argmax(np.maximum(lo - actual[:, 1], actual[:, 0] - hi)))
        reports[k] = dict(
            violations=int(inconsistent.sum()),
            encloses_reference=int(valid.sum()),
            wrong_near=int(bad_near.sum()),
            wrong_far=int(bad_far.sum()),
            inside=int((shown & (hi <= arrival.TOO_FAR)).sum()),
            mean_width_m=float(narrow.mean()),
            median_width_m=float(np.median(narrow)),
            worst_lower_over_m=max(0.0, float(np.max(lo - actual[:, 1]))),
            worst_upper_under_m=max(0.0, float(np.max(actual[:, 0] - hi))),
            example=dict(
                index=key, actual=actual[key].tolist(), observed=result[key].tolist()
            )
            if inconsistent.any()
            else None,
        )
        if k != "bias" and inconsistent.any():
            raise ValueError(f"distance contradiction {k} at {key}")
    return dict(reports=reports, measurements=digest(rows.tobytes() + actual.tobytes()))


def run(out, *, verify=False, count=COUNT, progress=None):
    data = check(SEED, count, progress)
    obj = dict(
        format="support-audit-1",
        scope="synthetic",
        seed=SEED,
        n=count,
        source={
            p.name: digest(p.read_bytes())
            for p in (Path(__file__), Path(C.__file__), Path(physical.__file__))
        },
        **data,
    )
    blob = canonical(obj) + b"\n"
    if verify:
        if out.read_bytes() != blob:
            raise ValueError("clearance audit changed")
    else:
        seal(out, blob)
    return digest(blob)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=COUNT)
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args()), progress=lambda x: print(x, flush=True)))
