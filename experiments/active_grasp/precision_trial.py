"""Paired simulated placements. Score both precision and all failed deliveries."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2 as cv
import mujoco
import numpy as np

from grasp_revisit import recording as R, trial as T
from rover_replay.records import canonical, digest, natural
from study_io.blocks import Archive
from . import (
    archive as A,
    bundles,
    calibrate,
    confirm,
    precise as P,
    summary,
    tail,
    tail_fit,
)

SIZES = dict(small=216, stress=120, solid=120, mixed=216, negative=216)
TARGETS = dict(within_10=0.010, within_5=0.005)
EVENTS = (*A.EVENTS, *TARGETS)


@dataclass(frozen=True)
class Readers:
    bundle: bundles.Bundle
    thresholds: dict
    offsets: dict
    key: str

    @classmethod
    def load(cls, thresholds, calibration, pilot=False):
        cut, key = confirm.limits(thresholds)
        offsets, identity = tail_fit.load(calibration, key, pilot)
        return cls(bundles.load(), cut, offsets, identity)


def fixture(part, i, pilot=False):
    natural(i, 0, (12 if pilot else SIZES[part]) - 1)
    seed = (1282120000 if pilot else 1282100000) + 1000 * list(SIZES).index(part) + i
    src = (
        A.fixture("small0", i % 180, pilot)
        if part == "small"
        else A.fixture(part, i, pilot)
    )
    return replace(src, seed=seed)


def run(part, i, r, pilot=False, *, reference=False):
    item = fixture(part, i, pilot)
    spec, rgb, z = calibrate.unpack(item)
    args = (spec, rgb, z, r.bundle, r.thresholds, r.offsets)
    plan = P.inspect(*args, full=True)
    if reference:
        fast = P.inspect(*args)
        if (
            fast.eyes != plan.eyes
            or fast.estimates != plan.estimates
            or any(plan.choices[k] != d for k, d in fast.choices.items())
        ):
            raise ValueError("different placement in the isolated reader")
    # The hidden object center enters after all choices are fixed.
    source = plan.choices["all_sites"]
    ref = (
        tail_fit.label(item, source.choice.pick)
        if source.proposed and item.label == "pick"
        else None
    )
    outcomes = T.score(item, plan.choices, profile=A.previous.PROFILE)
    for k, d in plan.choices.items():
        v = outcomes[k]
        if d.proposed:
            v.setdefault("shift_m", P.B.shift(d.choice.pick))
        v.update(
            lost=v.get("reason") == "lost_grip",
            site=digest(canonical(asdict(d.choice.pick))) if d.proposed else None,
            landing_xy=list(d.landing.offset_m) if d.proposed else None,
            **{
                event: v["verified"] and v["error_m"] <= bound
                for event, bound in TARGETS.items()
            },
        )
    row = dict(
        index=i,
        scene=asdict(item),
        capture=digest(canonical(spec)),
        eyes=plan.eyes,
        reference_m=ref,
        outcomes=outcomes,
    )
    return row, dict(events=vector(row, r.offsets))


def vector(row, offsets):
    values = row["outcomes"]
    negative = row["scene"]["label"] != "pick"
    source, lever = values["all_sites"], values["lever"]
    if (
        set(values) != set(P.METHODS)
        or set(row["eyes"]) != (set(tail.METHODS) if source["proposed"] else set())
        or (row["reference_m"] is not None) != (source["proposed"] and not negative)
        or len({d["frames"] for d in values.values()}) != 1
    ):
        raise ValueError("incomplete placement comparison")
    for k, method in (("lever", "learned"), ("fixed_anchor", "anchor")):
        selected = values[k]
        why = None
        if source["proposed"]:
            e = offsets[method].apply(row["eyes"][method])
            if e is None and source["shift_m"] < 0:
                why = "tail_support"
            elif e is not None and source["shift_m"] - e.hi < P.MIN_LEVER:
                why = "leverage"
        if (why is None and selected != source) or (
            why and (selected["proposed"] or selected["outcome"] != why)
        ):
            raise ValueError("unexpected grip change")
    events = []
    for k in P.METHODS:
        d = values[k]
        A.check_outcome(d, negative)
        if any(
            type(d[h]) is not bool or d[h] != (d["verified"] and d["error_m"] <= bound)
            for h, bound in TARGETS.items()
        ):
            raise ValueError("false placement threshold")
        if k in ("placed", "constant"):
            if any(
                d.get(j) != lever.get(j)
                for j in ("proposed", "site", "turn_rad", "proposal")
            ):
                raise ValueError("placement changed grasp or heading")
            if d["landing_xy"] == lever["landing_xy"] and d != lever:
                raise ValueError("different outcomes for identical placement")
        events.append([int(d[f]) for f in EVENTS])
    return np.asarray(events, "u1")


def validate(arrays, n):
    y = arrays["events"]
    if (
        set(arrays) != {"events"}
        or y.shape != (n, len(P.METHODS), len(EVENTS))
        or y.dtype != np.uint8
        or y.max() > 1
    ):
        raise ValueError("invalid placement events")


def repository(root, part, r, pilot):
    recipe = dict(
        format="observed-release-offset-v1",
        scope="synthetic",
        pilot=pilot,
        part=part,
        groups=12 if pilot else SIZES[part],
        chunk=3 if pilot else 12,
        methods=list(P.METHODS),
        events=list(EVENTS),
        profile=A.previous.PROFILE.sha256,
        calibration=r.key,
        prior=A.code(),
        trial=digest(Path(__file__).read_bytes()),
        numpy=np.__version__,
        opencv=cv.__version__,
        mujoco=mujoco.mj_versionString(),
    )
    return Archive(root / part, recipe, validate)


def load(root, part, r, pilot=False):
    src = repository(root, part, r, pilot)
    rows = []
    for i, (row, arrays) in enumerate(src.read()):
        if row["scene"] != asdict(fixture(part, i, pilot)) or not np.array_equal(
            vector(row, r.offsets), arrays["events"]
        ):
            raise ValueError("changed trial or decision")
        rows.append(row)
    return rows, src.inventory()[1]


def axial(rows, offsets):
    source = [r for r in rows if r["reference_m"] is not None]
    if not source:
        return None
    views = [r for r in source if all(r["eyes"][k] is not None for k in tail.METHODS)]
    info = {}
    errors = {}
    for k, v in offsets.items():
        data = [
            (r["reference_m"], v.apply(r["eyes"][k]))
            for r in source
            if r["eyes"][k] is not None
        ]
        info[k] = dict(
            n=len(data), covered=sum(bool(e.lo <= y <= e.hi) for y, e in data)
        )
        if views:
            errors[k] = np.array(
                [
                    abs(r["reference_m"] - v.apply(r["eyes"][k]).center_m) * 1000
                    for r in views
                ]
            )
            info[k]["common_mae_mm"] = float(errors[k].mean())
    return dict(
        eligible=len(source),
        common=len(views),
        methods=info,
        learned_minus_direct_mm=summary.estimate(
            errors["learned"] - errors["direct"], percent=False
        )
        if views
        else None,
    )


def paired(rows, target, control):
    result = summary.contrast(rows, target, control)
    for k in TARGETS:
        x = [
            int(v[target][k]) - int(v[control][k])
            for v in (r["outcomes"] for r in rows)
        ]
        result[k] = summary.estimate(x)
    matched = [
        (v[target], v[control])
        for v in (r["outcomes"] for r in rows)
        if v[target]["verified"]
        and v[control]["verified"]
        and v[target]["site"] == v[control]["site"]
    ]
    result["common_verified"] = len(matched)
    if matched:
        result["common_error_mm"] = summary.estimate(
            [(a["error_m"] - b["error_m"]) * 1000 for a, b in matched], percent=False
        )
    return result


def summarize(rows, offsets):
    methods = {}
    for k in P.METHODS:
        records = [r["outcomes"][k] for r in rows]
        verified = [d["error_m"] for d in records if d["verified"]]
        methods[k] = dict(
            **summary.tally(records),
            error_p50_mm=float(np.median(verified) * 1000) if verified else None,
            **{j: sum(d[j] for d in records) for j in TARGETS},
        )
    pairs = (
        ("placed", "lever"),
        ("placed", "constant"),
        ("placed", "corroborated"),
        ("placed", "baseline"),
        ("lever", "all_sites"),
        ("lever", "fixed_anchor"),
    )
    counts = {
        k: sum(
            r["outcomes"][k]["landing_xy"] != r["outcomes"]["lever"]["landing_xy"]
            for r in rows
        )
        for k in ("constant", "placed")
    }
    adverse = []
    for row in rows:
        incidents = {
            k: d.get("reason")
            for k, d in row["outcomes"].items()
            if d["unintended_contact"] or d["lost"]
        }
        if incidents:
            adverse.append(dict(seed=row["scene"]["seed"], events=incidents))
    return dict(
        n=len(rows),
        methods=methods,
        axial=axial(rows, offsets),
        changed=counts,
        paired={new + "_minus_" + old: paired(rows, new, old) for new, old in pairs},
        adverse=adverse,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("thresholds", type=Path)
    p.add_argument("calibration", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("parts", nargs="*")
    p.add_argument("--score", type=Path)
    p.add_argument("--reference", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    if (a.score is None) == (not a.parts) or any(k not in SIZES for k in a.parts):
        p.error("choose either --score PATH or parts from " + ", ".join(SIZES))
    cv.setNumThreads(1)
    r = Readers.load(a.thresholds, a.calibration, a.pilot)
    for part in a.parts:
        src = repository(a.root, part, r, a.pilot)
        key = src.publish(
            lambda i: run(part, i, r, a.pilot, reference=a.reference),
            verify=a.verify,
            progress=lambda i, t: print(
                part, i, src.recipe["groups"], round(t, 1), flush=True
            ),
        )
        if load(a.root, part, r, a.pilot)[1] != key:
            raise ValueError("changed placement archive")
        print(part, key, flush=True)
    if a.score:
        groups = {}
        keys = {}
        complete = []
        for part in SIZES:
            rows, keys[part] = load(a.root, part, r, a.pilot)
            groups[part] = summarize(rows, r.offsets)
            if part != "negative":
                complete.extend(rows)
        if len({r["capture"] for r in complete}) != len(complete):
            raise ValueError("duplicate transfer")
        groups["positive"] = summarize(complete, r.offsets)
        for k, v in groups.items():
            print(
                k,
                {
                    s: [
                        d[j]
                        for j in ("verified", "within_10", "unintended_contact", "lost")
                    ]
                    for s, d in v["methods"].items()
                },
            )
        doc = dict(
            format="observed-release-score-v1",
            scope="synthetic",
            pilot=a.pilot,
            calibration=r.key,
            parts=keys,
            groups=groups,
        )
        print(R.save(a.score, canonical(doc) + b"\n", a.verify))


if __name__ == "__main__":
    main()
