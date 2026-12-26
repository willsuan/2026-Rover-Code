"""Replay whole synthetic grasp decisions after independent sensor changes."""

from __future__ import annotations

import argparse
import io
from dataclasses import asdict, replace
from pathlib import Path
from collections import Counter

import cv2 as cv
import mujoco
import numpy as np

from grasp_revisit import recording as R, trial as T
from grip_depth import clearance
from near_surface import archive as earlier
from rover_replay.records import canonical, digest, natural
from study_io.blocks import Archive
from . import (
    archive as A,
    calibrate,
    motion,
    precise as P,
    precision_trial as Q,
    sensors,
    summary,
)

SIZES = dict(small=144, mixed=144, negative=72)
CONDITIONS = ("nominal", "pattern", "yaw", "both")
METHODS = ("placed", "independent", "no_rgb")
DEGREES = 0.25


def fixture(part, i, pilot=False):
    natural(i, 0, (12 if pilot else SIZES[part]) - 1)
    seed = (1284120000 if pilot else 1284100000) + list(SIZES).index(part) * 1000 + i
    return replace(
        A.fixture("small0" if part == "small" else part, i, pilot), seed=seed
    )


def signature(rgb, z):
    return dict(
        color=digest(rgb.tobytes()) if rgb is not None else None,
        ranges=digest(z.tobytes()) if z is not None else None,
    )


def veto(d, direct, pair, depth, limit):
    """Only inspect depth evidence at the already proposed grip."""
    if not d.proposed:
        return d, {}
    if tuple(v.index for v in pair) != (0, 1) or depth.shape != (2, d.frames, 160, 160):
        raise ValueError("partial range check")
    tests = {}
    why = None
    if direct is None:
        why = "range_tail_missing"
    else:
        lower = P.B.shift(d.choice.pick) - direct.hi
        tests["lever_lower_m"] = lower
        if lower < P.MIN_LEVER:
            why = "range_lever"
    checks = [
        clearance.check(clearance.cloud((v,)), d.choice.pick.chosen) for v in pair
    ]
    tests["pad_checks"] = [asdict(v) for v in checks]
    if any(v.outcome != "clear" for v in checks):
        why = why or "per_eye_clearance"
    if d.frames == 9:
        neutral = np.zeros((*depth.shape, 3), np.uint8)
        data = motion.calculate(pair, neutral, depth, None, ("local",))
        tests["range_disagreement"] = motion.scores(data)["local"]
        if tests["range_disagreement"] > limit:
            why = why or "range_motion"
    return (P.B.decline(d, why) if why else d), tests


def observe(spec, rgb, z, r):
    """With no depth, no supported grip exists. Never inherit a previous pose."""
    if z is None:
        return None, dict(reason="missing_images")
    color = np.full((*z.shape, 3), 127, np.uint8) if rgb is None else rgb
    blob = io.BytesIO()
    np.savez(blob, rgb=color, depth=z)
    spec = dict(spec, sha256=digest(blob.getvalue()))
    plan = P.inspect(spec, color, z, r.bundle, r.thresholds, r.offsets)
    d = plan.choices["placed"]
    if rgb is None:
        return {"no_rgb": d}, {}
    evidence = {}
    checked = d
    if d.proposed:
        pair, _, depth = P.window(spec, color, z, d)
        checked, evidence = veto(
            d, plan.estimates["direct"], pair, depth, r.bundle.limits["local"]
        )
    return dict(placed=d, independent=checked), evidence


def interventions(item, i, r):
    spec, rgb, z = calibrate.unpack(item)
    shifted = DEGREES * (1 if (i + i // 72) % 2 == 0 else -1)
    color = earlier.pattern(rgb, item.seed)
    changed = sensors.perturb(item, z, shifted)
    if not np.array_equal(z[:, :5], changed[:, :5], equal_nan=True):
        raise ValueError("changed an earlier measurement")
    outage, missing = observe(spec, None, None, r)
    if outage is not None:
        raise ValueError("proposal without a camera")
    decisions, probes, changed_inputs = {}, {}, {}
    for x, y, depth in (("nominal", "pattern", z), ("yaw", "both", changed)):
        neutral, _ = observe(spec, None, depth, r)
        for condition, video in ((x, rgb), (y, color)):
            plan, probes[condition] = observe(spec, video, depth, r)
            changed_inputs[condition] = signature(video, depth)
            for method, d in {**plan, **neutral}.items():
                decisions[condition + "." + method] = d
    for x, y in (("nominal", "yaw"), ("pattern", "both")):
        for method in METHODS:
            a, b = (decisions[c + "." + method] for c in (x, y))
            if a.frames != b.frames or a.frames == 5 and a != b:
                raise ValueError("a late fault affected a prefix decision")
    data = dict(
        input=digest(canonical(spec)),
        captures=changed_inputs,
        yaw_deg=shifted,
        evidence=probes,
        # A later detector can only veto a frozen primary proposal. Keep
        # these pre-physics inputs separate from all mechanical outcomes.
        readings={
            c: dict(
                frames=d.frames,
                site=asdict(d.choice.pick) if d.proposed else None,
            )
            for c in CONDITIONS
            for d in (decisions[c + ".placed"],)
        },
        outage=missing,
    )
    return decisions, data


def generate(part, i, r, pilot):
    item = fixture(part, i, pilot)
    decisions, evidence = interventions(item, i, r)
    # Hidden geometry and labels are used only after all methods have returned.
    outcomes = T.score(item, decisions, profile=A.previous.PROFILE)
    for k, d in decisions.items():
        v = outcomes[k]
        v.update(
            lost=v.get("reason") == "lost_grip",
            site=digest(canonical(asdict(d.choice.pick))) if d.proposed else None,
            landing_xy=list(d.landing.offset_m) if d.proposed else None,
            **{
                event: v["verified"] and v["error_m"] <= bound
                for event, bound in Q.TARGETS.items()
            },
        )
    row = dict(index=i, scene=asdict(item), outcomes=outcomes, **evidence)
    return row, dict(events=vector(row))


def vector(row):
    y = []
    values = row["outcomes"]
    negative = row["scene"]["label"] != "pick"
    if (
        row["outage"] != {"reason": "missing_images"}
        or set(values) != {c + "." + k for c in CONDITIONS for k in METHODS}
        or abs(row["yaw_deg"]) != DEGREES
    ):
        raise ValueError("incomplete sensor comparison")
    for c in CONDITIONS:
        p = values[c + ".placed"]
        g = values[c + ".independent"]
        proposal = row["readings"][c]
        site = proposal["site"]
        if proposal["frames"] != p["frames"] or p["site"] != (
            digest(canonical(site)) if site else None
        ):
            raise ValueError("changed observed grip")
        if (g["proposed"] or not p["proposed"]) and g != p:
            raise ValueError("range screen changed a proposal")
        for k in METHODS:
            d = values[c + "." + k]
            A.check_outcome(d, negative)
            if any(
                d[event] != (d["verified"] and d["error_m"] <= bound)
                for event, bound in Q.TARGETS.items()
            ):
                raise ValueError("incorrect release count")
            y.append([int(d[field]) for field in Q.EVENTS])
    for x, z in (("nominal", "pattern"), ("yaw", "both")):
        if values[x + ".no_rgb"] != values[z + ".no_rgb"]:
            raise ValueError("color changed the neutral reader")
    return np.array(y, dtype=np.uint8)


def validate(arrays, n):
    x = arrays["events"]
    if (
        set(arrays) != {"events"}
        or x.shape != (n, len(CONDITIONS) * len(METHODS), len(Q.EVENTS))
        or x.dtype != np.uint8
        or x.max() > 1
    ):
        raise ValueError("invalid incident data")


def repository(root, part, r, pilot):
    recipe = dict(
        format="coupled-grip-sensors-v1",
        scope="synthetic",
        pilot=pilot,
        part=part,
        groups=12 if pilot else SIZES[part],
        chunk=3 if pilot else 6,
        conditions=list(CONDITIONS),
        methods=list(METHODS),
        events=list(Q.EVENTS),
        profile=A.previous.PROFILE.sha256,
        calibration=r.key,
        prior=A.code(),
        trial=digest(Path(__file__).read_bytes()),
        helpers={
            m.__name__: digest(Path(m.__file__).read_bytes())
            for m in (sensors, earlier, Q)
        },
        numpy=np.__version__,
        opencv=cv.__version__,
        mujoco=mujoco.mj_versionString(),
    )
    return Archive(root / part, recipe, validate)


def load(root, part, r, pilot=False):
    src = repository(root, part, r, pilot)
    rows = []
    for i, (row, data) in enumerate(src.read()):
        if row["scene"] != asdict(fixture(part, i, pilot)) or not np.array_equal(
            vector(row), data["events"]
        ):
            raise ValueError("changed intervention")
        rows.append(row)
    return rows, src.inventory()[1]


def compare(rows, new, old):
    changes = []
    changed = 0
    for row in rows:
        x, y = (row["outcomes"][k] for k in (new, old))
        if x.get("transfer") != y.get("transfer"):
            changed += 1
        for event in ("lost", "unintended_contact", "wrong_tool"):
            if x[event] != y[event]:
                changes.append(
                    dict(
                        seed=row["scene"]["seed"],
                        event=event,
                        change="new" if x[event] else "prevented",
                        hit=(x if x[event] else y).get("obstacle_hit"),
                    )
                )
    return dict(
        **Q.paired(rows, new, old),
        changed_attempts=changed,
        incidents=changes,
    )


def report(rows):
    def tally(records):
        return dict(
            **summary.tally(records),
            **{k: sum(d[k] for d in records) for k in Q.TARGETS},
            reasons=dict(Counter(d["outcome"] for d in records)),
        )

    groups = {}
    for c in CONDITIONS:
        names = {k: c + "." + k for k in METHODS}
        groups[c] = dict(
            methods={
                k: tally([r["outcomes"][name] for r in rows])
                for k, name in names.items()
            },
            independent_minus_placed=compare(
                rows, names["independent"], names["placed"]
            ),
            placed_minus_no_rgb=compare(rows, names["placed"], names["no_rgb"]),
            vs_nominal={
                k: compare(rows, name, "nominal." + k) for k, name in names.items()
            }
            if c != "nominal"
            else {},
        )
    return dict(
        n=len(rows),
        no_image=dict(
            holds=sum(r["outage"]["reason"] == "missing_images" for r in rows),
            motions=0,
        ),
        conditions=groups,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("thresholds", type=Path)
    p.add_argument("offsets", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("parts", nargs="*")
    p.add_argument("--score", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    if (a.score is None) == (not a.parts) or any(k not in SIZES for k in a.parts):
        p.error("choose parts or --score")
    r = Q.Readers.load(a.thresholds, a.offsets)
    cv.setNumThreads(0)
    for part in a.parts:
        src = repository(a.root, part, r, a.pilot)
        key = src.publish(
            lambda i: generate(part, i, r, a.pilot),
            verify=a.verify,
            progress=lambda n, t: print(
                part, n, src.recipe["groups"], round(t, 1), flush=True
            ),
        )
        if load(a.root, part, r, a.pilot)[1] != key:
            raise ValueError("changed sensor archive")
        print(part, key, flush=True)
    if a.score:
        groups = {}
        keys = {}
        seen = set()
        for part in SIZES:
            rows, keys[part] = load(a.root, part, r, a.pilot)
            initial = len(seen)
            seen.update(d["input"] for d in rows)
            if len(seen) != initial + len(rows):
                raise ValueError("duplicate sensor capture")
            groups[part] = report(rows)
            print(
                part,
                {
                    c: [
                        [
                            v[k]
                            for k in (
                                "verified",
                                "within_5",
                                "unintended_contact",
                                "lost",
                            )
                        ]
                        for v in group["methods"].values()
                    ]
                    for c, group in groups[part]["conditions"].items()
                },
            )
        doc = dict(
            format="coupled-grip-scores-v1",
            scope="synthetic",
            pilot=a.pilot,
            approval=False,
            calibration=r.key,
            archives=keys,
            groups=groups,
        )
        print(R.save(a.score, canonical(doc) + b"\n", a.verify))


if __name__ == "__main__":
    main()
