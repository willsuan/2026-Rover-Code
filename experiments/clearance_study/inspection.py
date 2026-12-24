"""Re-evaluate only the distance calculation on the same recorded stop."""

from __future__ import annotations

import argparse
from dataclasses import replace, asdict, dataclass
from pathlib import Path
import math
from collections import Counter

import numpy as np
import cv2
from rover_replay import clearance as C
from rover_replay.post_lock import PostLock
from rover_replay.records import canonical, digest, seal
from rover_dynamics.scores import paired
from post_approach import archive, mission, arrival, capture, optics, physical
from . import audit

ARMS = ("fixed", "map_region", "region")
HINGES = (7, 8, 12, 13)
# Cover the gap between a true cylinder and the scorer's 128-sided
# inscribed polygon including its 2 micrometre numerical allowance.
PAD = 0.00005


@dataclass(frozen=True)
class Axis:
    xy: tuple[float, float]
    allowance: float


def recover(req, data, horizon, now, original):
    """Reconstruct the individual projected points before interval reduction."""
    profile, end, expiry, exposures = arrival.validate(req, data, horizon, now)
    rig = replace(horizon.rig, height_m=exposures[-1][1].height_m)
    lock = PostLock(profile, rig, req.marker, req.epoch, fit_baseline_m=0.12)
    values = []
    for s, aligned, odom in exposures:
        est = lock.observe(
            now, aligned.image, odom, 0.14 * max(map(abs, s.rates)), s.yaw_rate
        )
        if (
            est is None
            or math.dist(est.xy, req.map_xy) > 0.36
            or (req.prior is not None and math.dist(est.xy, req.prior) > 0.095)
        ):
            raise ValueError("different axis observations")
        xy = end.pose.local(*est.xy)
        if xy[0] <= 0 or abs(math.atan2(xy[1], xy[0])) > 0.5:
            raise ValueError("direction")
        values.append(Axis(xy, 3 * est.sigma_m + 0.006))
    target = lock.target(now)
    if (
        len(values) != arrival.FRAMES
        or target is None
        or target.xy != original.xy
        or min(expiry, lock.expires) != original.expires_ms
        or now >= original.expires_ms
    ):
        raise ValueError("different terminal lock")
    return tuple(values), data.packets[-1].up.horizontal()


def determine(obs, measure, *, pad=PAD):
    if len(obs) != arrival.FRAMES:
        raise ValueError("need all three exposures")
    near, far = math.inf, -math.inf
    for hit in obs:
        if not math.isfinite(hit.allowance) or hit.allowance < 0.006:
            raise ValueError("invalid uncertainty")
        lo, hi = measure(hit.xy)
        if not 0 <= lo <= hi < math.inf:
            raise ValueError("empty geometry")
        near = min(near, lo - hit.allowance - pad)
        far = max(far, hi + hit.allowance + pad)
    reason = (
        "near_bound"
        if near < arrival.TOO_NEAR
        else "far_bound"
        if far > arrival.TOO_FAR
        else ""
    )
    return near, far, reason


def measurements(angles, key):
    eps = np.random.default_rng([key, 15171]).uniform(-1.0, 1.0, 4)
    return {
        k: C.Articulation(
            tuple(map(float, angles + e * eps + (audit.BIAS if k == "bias" else 0.0))),
            e,
        )
        for k, e in audit.ERROR.items()
    }


def recheck(scene, data, device, held, readings):
    now = scene.request.stop_ms + mission.DELAY
    original = arrival.check(scene.request, data, device.horizon, now=now, held=held)
    if original.near_m is None:
        if original.indicated or original.reason in ("near_bound", "far_bound"):
            raise ValueError("missing distance")
        return {k: original for k in audit.RULES}
    observations, H = recover(scene.request, data, device.horizon, now, original)
    ref = determine(observations, lambda q: arrival.witnesses(q, H), pad=0.0)
    if ref != (original.near_m, original.far_m, original.reason):
        raise ValueError("unmatched interval")
    results = {"original": original}
    for name in audit.RULES[1:]:
        sensors = None if name == "support" else readings[name]
        p = C.Projection(H, sensors)
        lo, hi, why = determine(observations, p.bounds)
        results[name] = replace(original, reason=why, near_m=lo, far_m=hi)
    return results


def compare(row, arrays, k, seed, part):
    idx = row["index"]
    c, scene = mission.conditions(seed, part, idx)
    arm = row["arms"][k]
    raw = {key: v[mission.ARMS.index(k)] for key, v in arrays.items()}
    if k == "region":
        prior = row["survey"]["hint"]["xy"]
        if prior is not None:
            scene = replace(scene, request=replace(scene.request, prior=tuple(prior)))
    device = optics.lens("wide")
    record = capture.record(mission.trace_view(raw), scene, device)
    if list(record.receipts) != arm["shots"]["wide"]:
        raise ValueError("different exposures")
    truth = asdict(physical.measure(c.ground, raw["qpos"], mission.station(scene)))
    if canonical(truth) != canonical(arm["gap"]):
        raise ValueError("mechanism reconstruction")
    held = arm["summary"]["first_hold"] is not None
    readings = measurements(raw["qpos"][-1, list(HINGES)], scene.key)
    checks = recheck(scene, record, device, held, readings)
    out = {}
    for rule, decision in checks.items():
        v = asdict(decision)
        test = mission.assess(v, truth, scene, raw, held)
        if rule == "original" and (
            canonical(v) != canonical(arm["checks"]["wide"])
            or canonical(test) != canonical(arm["outcome"]["wide"])
        ):
            raise ValueError(f"unmatched original on {part} {idx} {k}")
        if decision.near_m is not None:
            test["contradiction"] = (
                decision.near_m > truth["final"]["hi_m"]
                or decision.far_m < truth["final"]["lo_m"]
            )
        else:
            test["contradiction"] = False
        out[rule] = dict(
            near_m=decision.near_m, far_m=decision.far_m, reason=decision.reason, **test
        )
    return out


def analyze(rows):
    summary = {}
    for rule in audit.RULES:
        group = [r[rule] for r in rows]

        def columns(name):
            return {
                k: np.array([r[name][k] for r in rows], dtype=bool)
                for k in ("success", "incorrect", "range_error")
            }

        a = columns(rule)
        b = columns("original")
        facts = {
            k: int(sum(v[k] for v in group))
            for k in (
                "success",
                "indicated",
                "incorrect",
                "strike",
                "range_error",
                "physical",
                "contradiction",
            )
        }
        summary[rule] = dict(
            n=len(group),
            **facts,
            reasons=dict(Counter(x["reason"] or "accepted" for x in group)),
            gained=np.flatnonzero(a["success"] & ~b["success"]).tolist(),
            lost=np.flatnonzero(~a["success"] & b["success"]).tolist(),
            wrong_indices=np.flatnonzero(a["incorrect"]).tolist(),
            change=paired(a, b)["candidate_minus_reference"] if len(rows) > 1 else None,
        )
    return summary


def run(root, out, parts, *, verify=False, progress=None):
    cv2.setNumThreads(1)
    for part in parts:
        a = archive.stored(root, part)
        if (
            a.recipe["groups"] != archive.SIZES[part]
            or a.recipe["seed"] != archive.SEED
        ):
            raise ValueError("unexpected archive")
        records = {k: [] for k in ARMS}
        for row, arrays in a.read():
            for k in ARMS:
                records[k].append(compare(row, arrays, k, archive.SEED, part))
            if progress and (row["index"] + 1) % 32 == 0:
                progress(f"{part} {row['index'] + 1}/{archive.SIZES[part]}")
        info = dict(
            format="post-distance-1",
            scope="synthetic",
            part=part,
            code={
                p.name: digest(p.read_bytes())
                for p in (Path(__file__), Path(C.__file__), Path(audit.__file__))
            },
            source=a.inventory()[1],
            summary={k: analyze(data) for k, data in records.items()},
            bootstrap=dict(samples=4000, seed=2731),
            records=records,
        )
        blob = canonical(info) + b"\n"
        path = out / (part + ".json")
        if verify:
            if path.read_bytes() != blob:
                raise ValueError("clearance comparison changed")
        else:
            seal(path, blob)
        if progress:
            progress(f"{part} {digest(blob)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("parts", nargs="+", choices=archive.SIZES)
    p.add_argument("--verify", action="store_true")
    run(**vars(p.parse_args()), progress=lambda x: print(x, flush=True))
