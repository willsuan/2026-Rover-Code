"""Can a frozen, paired ray score withdraw a hazardous grip before contact?

The proposed pose is fixed by the coupled sensor study. No alternative
action can be generated. Every refusal remains in the paired denominator.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import math

import cv2 as cv
import numpy as np

from active_grasp import (
    calibrate,
    faults,
    precise,
    precision_trial,
    sensors,
    summary,
)
from grasp_revisit import recording as R, trial as T
from grip_depth.proposal import D
from low_obstacles.geometry import Basis
from near_surface import archive as earlier
from rover_replay.records import canonical, digest, parse

from . import models as M, observe as O

METHODS = ("point", "joint", "learned", *O.MODELS)
EVENTS = (
    "proposed",
    "mechanical",
    "verified",
    "within_5",
    "within_10",
    "unintended_contact",
    "lost",
    "wrong_tool",
)
SIDES = np.arange(0.023, 0.048, 0.002)
X, Y = np.meshgrid(np.arange(-0.024, 0.025, 0.002), np.r_[-SIDES[::-1], SIDES])
COUNT = 288


def project(v, source, frame):
    x, y = frame.table(X, Y)
    samples = np.stack([x - 0.500, y - 0.083, np.full_like(x, 0.007)], axis=-1)
    p = samples @ v.rig.rotation.T + v.rig.translation
    u, w = np.moveaxis(
        np.rint(79.5 + v.image.focal * p[..., :2] / p[..., 2:]).astype(int), -1, 0
    )
    inside = (u >= 0) & (w >= 0) & (u < 160) & (w < 160)
    u, w = u.clip(0, 159), w.clip(0, 159)
    direction = (D[w, u] * [1 / v.image.focal, 1 / v.image.focal, 1]) @ v.rig.rotation
    eye = -v.rig.translation @ v.rig.rotation
    high = eye + direction * ((0.032 - eye[2]) / direction[..., 2:])
    _, b = frame.coordinates(high[..., 0] + 0.500, high[..., 1] + 0.083)
    supported = (
        inside
        & source.keep[w, u]
        & (abs(b) > 0.019)
        & (abs(source.mm["point"][w, u]) < 20)
    )
    return w * 160 + u, supported


def measure(views, rgb, z, chosen, kernel, predictors):
    """Assess the proposed pad strips. A low score can never insert a grip."""
    if z.shape != (2, 9, 160, 160):
        raise ValueError("nine paired frames required")
    frame = Basis(*chosen["point"][:2], chosen["angle"])
    obs = O.extract(views, rgb, z, kernel)
    mapping = [
        project(v, source, frame) for v, source in zip(views, obs.eyes, strict=True)
    ]
    seen = mapping[0][1] & mapping[1][1]
    support = [float(seen[Y * side > 0].mean()) for side in (-1, 1)]
    if min(support) < 0.4:
        return dict(support=support, scores=None)
    eyes = []
    for i, (flat, _) in enumerate(mapping):
        idx = flat[seen]
        x = obs.features(i, idx)
        values = [
            predictors[k](x)[1] if k in O.MODELS else obs.eyes[i].mm[k].ravel()[idx]
            for k in METHODS
        ]
        eyes.append(np.stack(values))
    scores = np.minimum(*eyes).max(1)
    if not np.isfinite(scores).all():
        raise ValueError("invalid paired responses")
    return dict(
        support=support, scores=dict(zip(METHODS, scores.tolist(), strict=True))
    )


def levels(records, pilot):
    good = [d["scores"] for d in records if d["scores"] is not None]
    if len(good) < (2 if pilot else 72):
        raise ValueError("insufficient supported empty proposals")
    rank = min(len(good), math.ceil(0.95 * (1 + len(good))))
    return dict(
        eligible=len(records),
        n=len(good),
        rank=rank,
        limits={k: sorted(v[k] for v in good)[rank - 1] for k in METHODS},
    )


def identity(r, key, pilot):
    return dict(
        format="ray-evidence-corridor-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        prior=r.key,
        model=key,
        source=digest(Path(__file__).read_bytes()),
        count=24 if pilot else COUNT,
        start=1285320000 if pilot else 1285300000,
    )


def fit(r, predictors, key, pilot):
    meta = identity(r, key, pilot)
    rows = []
    for i in range(meta["count"]):
        item = T.Scene(meta["start"] + i, "empty", "holes")
        spec, rgb, z = calibrate.unpack(item)
        d = precise.inspect(spec, rgb, z, r.bundle, r.thresholds, r.offsets).choices[
            "placed"
        ]
        if d.proposed and d.frames == 9:
            value = measure(
                R.prepare(spec, rgb, z).final,
                rgb,
                z,
                asdict(d.choice.pick.chosen),
                r.bundle.model,
                predictors,
            )
            rows.append(dict(input=digest(canonical(spec)), **value))
        if (i + 1) % 24 == 0:
            print(i + 1, len(rows), flush=True)
    return dict(**meta, records=rows, **levels(rows, pilot))


def check(spec, rgb, depth, readings, kernel, predictors):
    result = {}
    for c, observation in readings.items():
        site = observation["site"]
        if site is not None and observation["frames"] == 9:
            x, z = rgb[c], depth[c]
            views = R.prepare(spec, x, z).final
            result[c] = measure(views, x, z, site["chosen"], kernel, predictors)
    return result


def replay(item, row, kernel, predictors):
    """Reconstruct the actual sensor conditions before applying the veto."""
    readings = row["readings"]
    if not any(v["site"] and v["frames"] == 9 for v in readings.values()):
        return {}
    spec, rgb, z = calibrate.unpack(item)
    pattern = earlier.pattern(rgb, item.seed)
    shifted = sensors.perturb(item, z, row["yaw_deg"])
    colors = dict(nominal=rgb, pattern=pattern, yaw=rgb, both=pattern)
    depths = dict(nominal=z, pattern=z, yaw=shifted, both=shifted)
    if digest(canonical(spec)) != row["input"] or any(
        faults.signature(colors[c], depths[c]) != row["captures"][c] for c in colors
    ):
        raise ValueError("different sensor condition")
    return check(spec, colors, depths, readings, kernel, predictors)


def summarize(rows, observations, condition, limits):
    proposals = [r["outcomes"][condition + ".placed"] for r in rows]
    events = {k: np.array([r[k] for r in proposals], bool) for k in EVENTS}
    eligible = np.array([r["frames"] == 9 and r["proposed"] for r in proposals])
    if not np.array_equal(eligible, [condition in v for v in observations]):
        raise ValueError("missing proposal assessment")

    def results(denied):
        if np.any(denied & ~eligible):
            raise ValueError("unexpected veto")
        diff = {
            k: summary.estimate(-(v & denied).astype(float))
            for k, v in events.items()
            if k not in ("mechanical", "wrong_tool")
        }
        out = {k: int((v & ~denied).sum()) for k, v in events.items()}
        remaining = (
            events["mechanical"]
            & ~events["verified"]
            & ~events["unintended_contact"]
            & ~events["lost"]
            & ~denied
        )
        return dict(
            **out,
            holds=len(rows) - out["proposed"],
            early_refusals=out["proposed"] - out["mechanical"] - out["wrong_tool"],
            other_failures=int(remaining.sum()),
            additional_holds=int(denied.sum()),
            paired_pp=diff,
            stopped_incidents=[
                rows[j]["scene"]["seed"]
                for j in np.flatnonzero(
                    denied & (events["unintended_contact"] | events["lost"])
                )
            ],
        )

    methods = {"placed": results(np.zeros(len(rows), bool))}
    unsupported = np.array(
        [condition in v and v[condition]["scores"] is None for v in observations]
    )
    for key, limit in limits.items():
        denied = np.array(
            [
                condition in v
                and (
                    v[condition]["scores"] is None
                    or v[condition]["scores"][key] > limit
                )
                for v in observations
            ]
        )
        methods[key] = results(denied)
    return dict(
        n=len(rows),
        eligible=int(eligible.sum()),
        insufficient=int(unsupported.sum()),
        methods=methods,
    )


def evaluate(root, r, predictors, signature, thresholds, pilot):
    raw = thresholds.read_bytes()
    doc = parse(raw)
    if (
        raw != canonical(doc) + b"\n"
        or any(doc[k] != v for k, v in identity(r, signature, pilot).items())
        or any(doc[k] != v for k, v in levels(doc["records"], pilot).items())
    ):
        raise ValueError("different corridor calibration")
    archives = {}
    groups = {}
    evidence = {}
    for part in faults.SIZES:
        rows, archives[part] = faults.load(root, part, r, pilot)
        observations = [
            replay(faults.fixture(part, i, pilot), row, r.bundle.model, predictors)
            for i, row in enumerate(rows)
        ]
        groups[part] = {}
        for c in faults.CONDITIONS:
            result = summarize(rows, observations, c, doc["limits"])
            groups[part][c] = result
            if part != "negative":
                print(
                    part,
                    c,
                    {
                        k: [v[j] for j in ("verified", "unintended_contact", "lost")]
                        for k, v in result["methods"].items()
                    },
                    flush=True,
                )
        evidence[part] = observations
    return dict(
        format="paired-ray-vetoes-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        archives=archives,
        model=signature,
        calibration=digest(raw),
        groups=groups,
        observations=evidence,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("thresholds", type=Path)
    p.add_argument("offsets", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("gates", type=Path)
    p.add_argument("--score", type=Path, nargs=2, metavar=("ARCHIVE", "REPORT"))
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    r = precision_trial.Readers.load(a.thresholds, a.offsets)
    predictors, key = M.load(a.weights, a.pilot)
    cv.setNumThreads(0)
    if a.score:
        root, path = a.score
        result = evaluate(root, r, predictors, key, a.gates, a.pilot)
    else:
        path = a.gates
        result = fit(r, predictors, key, a.pilot)
        print(result["n"], result["limits"])
    print(R.save(path, canonical(result) + b"\n", a.verify))


if __name__ == "__main__":
    main()
