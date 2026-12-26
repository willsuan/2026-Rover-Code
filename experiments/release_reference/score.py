"""Score confirmed hits, missed evidence, misleading fits and geometric errors."""

from __future__ import annotations
import argparse
from pathlib import Path
from collections import Counter

import numpy as np
from active_grasp.summary import estimate
from optical_release import reader as R, score as S
from rover_replay.records import canonical, digest

from . import trial as T, observer as A, fixture as F

CONTRASTS = (
    ("independent", "raw"),
    ("independent", "checked"),
    ("independent_margin", "independent"),
    ("checked", "witness"),
    ("witness", "plate"),
    ("arm_only", "raw"),
    ("fallback", "independent"),
    ("fallback", "raw"),
)


def diagnostic(row, key, reviewer):
    v = T.answer(row, key, reviewer)
    if v["reason"] != "accepted":
        return None
    i = v["frame"]
    frame = row["observed"][key]["review"]["frames"][i]
    truth = row["measurements"][T.RAW]["truth"]
    e = (
        None
        if not frame["pose"]
        else float(np.linalg.norm(np.subtract(frame["pose"]["xy_mm"], truth["xy_mm"])))
    )
    return dict(
        frame=i,
        reason=frame["status"],
        registration_mm=row["residual_mm"][key][i],
        error_mm=e,
        covered=e is not None and v["radius_mm"] is not None and e <= v["radius_mm"],
        wrong_hit=v["state"] == "confirmed" and not truth["hit"],
    )


def method(rows, key, reviewer, truth):
    answers = [T.answer(r, key, reviewer) for r in rows]
    counts, flags = S.tabulate([v["state"] for v in answers], truth)
    accepted = [v for r in rows if (v := diagnostic(r, key, reviewer)) is not None]
    reg = [v["registration_mm"] for v in accepted]
    errors = [v["error_mm"] for v in accepted if v["error_mm"] is not None]
    counts.update(
        reasons=dict(Counter(v["reason"] for v in answers)),
        accepted=len(accepted),
        corrected=sum(v["frame"] != 0 for v in accepted),
        inaccurate=sum(e > 1 for e in reg),
        inaccurate_confirmed=sum(
            v["reason"] == "accepted"
            and v["state"] == "confirmed"
            and r["residual_mm"][key][v["frame"]] > 1
            for r, v in zip(rows, answers, strict=True)
        ),
        registration_mm=S.stats(reg),
        available=len(errors),
        error_mm=S.stats(errors),
        coverage=sum(v["covered"] for v in accepted),
        false_indices=[int(i) for i in np.flatnonzero(flags["false"])],
    )
    flags.update(
        accepted=np.array([v["reason"] == "accepted" for v in answers]),
        inaccurate=np.array(
            [
                v["reason"] == "accepted" and r["residual_mm"][key][v["frame"]] > 1
                for r, v in zip(rows, answers, strict=True)
            ]
        ),
    )
    return counts, flags


def difference(a, b):
    return {
        k: estimate(a[k].astype(int) - b[k].astype(int))
        for k in ("true", "false", "missed", "accepted", "inaccurate")
    }


def arm(frames):
    checks = [v["arm"] for v in frames if v["arm"] is not None]
    return dict(
        tested=len(checks),
        reasons=dict(Counter(v["reason"] for v in checks)),
        iou=S.stats([v["iou"] for v in checks if "iou" in v]),
        max_offset_mm=S.stats([v["maximum_mm"] for v in checks if "maximum_mm" in v]),
        observed_pixels=S.stats([v["pixels"] for v in checks if "pixels" in v]),
        blocked_rays=S.stats(
            [sum(z["occluded"] for z in v["eyes"]) for v in checks if "eyes" in v]
        ),
    )


def condition(rows, key, truth):
    methods = {}
    flags = {}
    for reviewer in A.METHODS:
        methods[reviewer], flags[reviewer] = method(rows, key, reviewer, truth)
    paired = {f"{a}_minus_{b}": difference(flags[a], flags[b]) for a, b in CONTRASTS}
    measured = [r for r in rows if r["observed"]]
    views = [r["observed"][key]["review"] for r in measured]
    hidden = [v for r in measured for v in r["occlusion"][key]]
    corrected = [
        v["frames"][j]
        for v in views
        if (j := v["methods"]["independent"]["frame"]) is not None
    ]
    visible = [len(set(q["visible"][0]).intersection(q["visible"][1])) for q in views]
    return dict(
        starts=len(rows),
        captures=len(views),
        methods=methods,
        paired_pp=paired,
        common_markers=S.stats(visible),
        missing_marker=sum(n < len(A.M.SURVEY) for n in visible),
        projected_ink=sum(v["ink"] for v in hidden),
        occluded_ink=sum(v["hidden"] for v in hidden),
        obscured_images=sum(v["hidden"] > 0 for v in hidden),
        witness=dict(Counter(v["witness"]["reason"] for v in views)),
        raw_arm=arm([v["frames"][0] for v in views]),
        checked_arm=arm(corrected),
    )


def group(rows):
    events = [T.O.events(r, T.RAW) for r in rows]
    totals = {k: sum(v[k] for v in events) for k in T.O.EVENTS}
    truth = np.array([v["within_5"] for v in events], bool)
    reads = [r["measurements"][T.RAW] for r in rows if r["measurements"][T.RAW]]
    return dict(
        starts=len(rows),
        transfer=totals,
        post_contact=sum(bool(m["added_contact"]) for m in reads),
        stop_reasons=dict(
            Counter(
                (m["reason"] or m["ledger"] or m["phase"])
                for m in reads
                if not m["verified"]
            )
        ),
        conditions={k: condition(rows, k, truth) for k in F.CASES},
    )


def report(folder, pilot):
    b = T.O.E.Readers.load()
    profile = A.Profile.issued()
    groups = {}
    archives = {}
    for part in T.SIZES:
        rows, archives[part] = T.load(folder, part, b, pilot, profile)
        groups[part] = group(rows)
    return dict(
        format="receiving-reference-results-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        groups=groups,
        archives=archives,
        score=digest(Path(__file__).read_bytes()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    T.O.arguments(p)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    data = report(a.root, a.pilot)
    print(R.save(a.output, canonical(data) + b"\n", a.verify))
    for k, g in data["groups"].items():
        print(k, g["starts"], g["transfer"]["within_5"])
        if k != "negative":
            for name in ("nominal", "both", "shared", "coupled"):
                m = g["conditions"][name]["methods"]
                print(
                    name,
                    [
                        (m[t]["true"], m[t]["false"])
                        for t in (
                            "raw",
                            "checked",
                            "arm_only",
                            "independent",
                            "fallback",
                        )
                    ],
                )


if __name__ == "__main__":
    main()
