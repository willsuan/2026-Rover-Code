"""Evaluate peripheral vetoes without duplicating any starting requests."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from active_grasp.summary import estimate
from optical_release.reader import save
from rover_replay.records import canonical, digest
from static_witness import score as Z

from . import trial as A, support as P, reader as Y

T = A.T
BASELINES = ("history", "geometry", "learned", "strict_geometry", "strict_learned")
MAIN = (
    "common",
    "moved",
    "small_common",
    "moving_common",
    "moving_moved",
    "skirt_common",
    "skirt_moved",
)


def counts(flags, base):
    withdrawn = base["accepted"] & ~flags["accepted"]
    flags["false_hold"] = withdrawn & ~base["inaccurate"]
    result = {key: int(flags[key].sum()) for key in Z.MEASURES}
    result["false_holds"] = result.pop("false_hold")
    return dict(
        **result,
        added_holds=int(withdrawn.sum()),
        lost_true=int((base["true"] & ~flags["true"]).sum()),
        removed_false=int((base["false"] & ~flags["false"]).sum()),
        inaccurate_confirmed=int((flags["inaccurate"] & flags["confirmed"]).sum()),
    )


def withdraw(mask, base):
    """No candidate veto can create a new confirmation or move a placement."""
    if np.any(mask & ~base["accepted"]):
        raise ValueError("veto on an unaccepted prior")
    flags = {
        k: base[k] & ~mask
        for k in (
            "accepted",
            "confirmed",
            "inaccurate",
            "true",
            "false",
            "covered",
            "excluded",
        )
    }
    flags["missed"] = base["missed"] | (base["true"] & mask)
    return flags


def contrast(a, b):
    return {k: estimate(a[k].astype(int) - b[k].astype(int)) for k in Z.MEASURES}


def diagnostic(traces):
    def summarize(key, prop):
        return T.reporting.stats([v[key][prop] for v in traces])

    return dict(
        activated=len(traces),
        no_top=sum(not v["positive"] for v in traces),
        positive_pixels=T.reporting.stats([v["positive"] for v in traces]),
        outside_identity=summarize("identity", "outside"),
        outside_candidate=summarize("candidate", "outside"),
        near_candidate=summarize("candidate", "near"),
        both_contradicted=sum(
            min(v[k]["outside"] for k in ("identity", "candidate")) >= P.GROUPS
            for v in traces
        ),
        corroborated=sum(not P.policy(v, "ambiguous")["strict"] for v in traces),
    )


def account(central, rows, key, truth, *, subset=False):
    original = A.CASES[key].central
    prior = {
        method: Z.outcomes(central, original, method, truth)[1] for method in BASELINES
    }
    base = prior["history"]
    baseline = {k: counts(v, base) for k, v in prior.items()}
    widths = {}
    for width in (P.PRIMARY,) if subset else P.WIDTHS:
        records = [
            row["observations"][key][str(width)] if row["observations"] else None
            for row in rows
        ]
        statistics = diagnostic(
            [r["evidence"] for r in records if r and r["evidence"] is not None]
        )
        methods, flags = {}, {}
        for name in Y.VETOES:
            mask = np.array([bool(r and r["withdraw"][name]) for r in records])
            flags[name] = withdraw(mask, base)
            methods[name] = counts(flags[name], base)
        if width == P.NATIVE or key.startswith("blind_"):
            if (
                methods["grouped"] != baseline["history"]
                or methods["hybrid"] != baseline["learned"]
                or methods["strict_hybrid"] != baseline["strict_learned"]
                or methods["strict"]["added_holds"] != statistics["activated"]
            ):
                raise ValueError("empty peripheral control changed a prior decision")
        effects = {}
        if width == P.PRIMARY and key in MAIN and not subset:
            effects = {
                "grouped_minus_history": contrast(flags["grouped"], base),
                "grouped_minus_learned": contrast(flags["grouped"], prior["learned"]),
                "strict_minus_history": contrast(flags["strict"], base),
            }
        widths[str(width)] = dict(
            statistics=statistics,
            methods=methods,
            effects_pp=effects,
        )
    return dict(starts=len(rows), central=original, baseline=baseline, widths=widths)


def group(central, rows):
    events = [T.O.events(r, T.S.RAW) for r in central]
    truth = np.array([e["within_5"] for e in events], bool)
    measured = [
        r["measurements"][T.S.RAW] for r in central if r["measurements"][T.S.RAW]
    ]
    seen = [r for r in rows if r["observations"]]
    checks = [item for r in seen for audit in r["checks"].values() for item in audit]
    changed = {}
    for shape in ("moving", "skirt"):
        for suffix, fixed in (("common", "fixed"), ("moved", "moved")):
            key = shape + "_" + suffix
            changed[key] = sum(r["streams"][key] != r["streams"][fixed] for r in seen)
    strata = {}
    for has_boxes, name in ((True, "obstacle"), (False, "empty")):
        use = np.array([bool(r["obstacles"]) == has_boxes for r in central])
        if not np.any(use):
            continue
        records = [r for i, r in enumerate(central) if use[i]]
        selected = [r for i, r in enumerate(rows) if use[i]]
        strata[name] = {
            k: account(records, selected, k, truth[use], subset=True) for k in MAIN
        }
    return dict(
        starts=len(rows),
        transfer={k: sum(e[k] for e in events) for k in T.O.EVENTS},
        stops=dict(
            Counter(
                r["reason"] or r["ledger"] or r["phase"]
                for r in measured
                if not r["verified"]
            )
        ),
        post_contact=sum(bool(r["added_contact"]) for r in measured),
        captures=len(seen),
        checks=dict(
            total=sum(r["total"] for r in checks),
            boxes=sum(r["boxes"] for r in checks),
            max_m=max((r["max_m"] for r in checks), default=None),
        ),
        changed=changed,
        conditions={k: account(central, rows, k, truth) for k in A.CASES},
        by_background=strata,
    )


def report(root, folder, inputs, pilot):
    archives = {}
    groups = {}
    for part in T.G.TEST:
        central, original = T.load(root, part, inputs.static, pilot)
        rows, identity = A.load(folder, part, original, central, inputs, pilot)
        archives[part] = dict(central=original, outer=identity)
        groups[part] = group(central, rows)
    return dict(
        format="outer-depth-comparison-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        survey=Y.ISSUED,
        single_ray_union=len(A.X.selection(inputs.plans)),
        strips=[plan.spec() for plan in inputs.plans.values()],
        primary_width=P.PRIMARY,
        archives=archives,
        groups=groups,
        score=digest(Path(__file__).read_bytes()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    A.arguments(p)
    p.add_argument("report", type=Path)
    a = p.parse_args()
    inputs = A.Inputs.load(a.model, a.pilot)
    data = report(a.root, a.output, inputs, a.pilot)
    print(save(a.report, canonical(data) + b"\n", a.verify))
    for part, values in data["groups"].items():
        print(part, values["transfer"], values["checks"])
        if part == "negative":
            continue
        for key in MAIN:
            c = values["conditions"][key]
            m = {**c["baseline"], **c["widths"][str(P.PRIMARY)]["methods"]}
            print(
                key,
                [
                    (
                        m[v]["true"],
                        m[v]["false"],
                        m[v]["inaccurate"],
                        m[v]["false_holds"],
                    )
                    for v in ("history", "learned", *Y.VETOES)
                ],
            )


if __name__ == "__main__":
    main()
