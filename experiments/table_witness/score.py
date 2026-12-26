"""Compare all held and attempted tasks, keeping incident changes visible."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from active_grasp import summary
from grasp_revisit import recording as R
from rover_replay.records import canonical, digest

from . import trial as T

PAIRS = (
    ("common_aligned", "common_raw"),
    ("common_aligned", "nominal"),
    ("common_aligned", "common_one_eye"),
    ("common_aligned", "common_check_only"),
    ("common_strict", "common_aligned"),
    ("common_plane", "common_aligned"),
    ("nominal_checked", "nominal"),
    ("nominal_plane", "nominal_checked"),
    ("moved_checked", "moved_unchecked"),
    ("moved_checked", "nominal"),
    ("tilt_checked", "tilt_raw"),
    ("tilt_plane", "tilt_checked"),
)


def totals(rows, name):
    values = [r["outcomes"][name] for r in rows]
    extra = {k: sum(v[k] for v in values) for k in T.EVENTS if k not in T.A.EVENTS}
    additional = (
        0
        if name in ("nominal", "common_raw", "tilt_raw")
        else 1
        if name == "common_one_eye"
        else 2
    )
    return dict(
        **summary.tally(values),
        **extra,
        auxiliary_per_start=additional,
        contact_source=dict(
            Counter(
                v.get("reason") or "unknown" for v in values if v["unintended_contact"]
            )
        ),
    )


def paired(rows, k, base):
    incidents = []
    changes = {}
    for name in (
        "verified",
        "within_5",
        "within_10",
        "unintended_contact",
        "lost",
        "mechanical_refusal",
        "other_failure",
        "wrong_tool",
        "registration_hold",
    ):
        diff = np.array(
            [int(r["outcomes"][k][name]) - int(r["outcomes"][base][name]) for r in rows]
        )
        changes[name] = summary.estimate(diff)
        if name in (
            "lost",
            "unintended_contact",
            "wrong_tool",
            "mechanical_refusal",
            "other_failure",
        ):
            for index in np.flatnonzero(diff):
                row = rows[index]
                new = diff[index] > 0
                v = row["outcomes"][k if new else base]
                incidents.append(
                    dict(
                        seed=row["scene"]["seed"],
                        event=name,
                        change="new" if new else "prevented",
                        reason=v.get("reason"),
                        impact=v.get("obstacle_hit"),
                    )
                )
    return dict(**changes, incidents=incidents)


def report(rows):
    ranges = {}
    for key in ("nominal", "common", "tilt", "ranges_high", "one_depth"):
        reasons = Counter()
        all_pass = 0
        for row in rows:
            group = [s["reason"] for s in row["audits"][key]["planes"]]
            reasons.update(group)
            all_pass += group == ["consistent"] * 2
        ranges[key] = dict(
            pairs=len(rows), pairs_passed=all_pass, individual_views=dict(reasons)
        )
    return dict(
        starts=len(rows),
        methods={k: totals(rows, k) for k in T.METHODS},
        paired_pp={k + "_minus_" + base: paired(rows, k, base) for k, base in PAIRS},
        marker_reasons={
            key: dict(Counter(r["audits"][key]["measurement"]["reason"] for r in rows))
            for key in T.CONDITIONS
        },
        ranges=ranges,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    T.arguments(p)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    bundle = T.readers(a)
    archives, groups = {}, {}
    seen = set()
    for part in T.SIZES:
        rows, archives[part] = T.load(a.root, part, bundle, a.pilot)
        n = len(seen)
        seen.update(r["input"] for r in rows)
        if len(seen) != n + len(rows):
            raise ValueError("duplicate held capture")
        groups[part] = report(rows)
        print(
            part,
            {
                k: [v[f] for f in ("verified", "unintended_contact", "lost", "holds")]
                for k, v in groups[part]["methods"].items()
            },
        )
    doc = dict(
        format="table-registration-score-v1",
        scope="synthetic",
        approval=False,
        pilot=a.pilot,
        archives=archives,
        groups=groups,
        source=digest(Path(__file__).read_bytes()),
    )
    print(R.save(a.output, canonical(doc) + b"\n", a.verify))


if __name__ == "__main__":
    main()
