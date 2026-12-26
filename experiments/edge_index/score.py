"""Measure the availability and error costs of bounded angular interpretation."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from edge_witness import score as W
from optical_release.reader import save
from rover_replay.records import canonical, digest
from static_witness import score as Z

from . import trial as R, ambiguity as B

T = R.T
PRIMARY = "mixed_moved"
CONTRASTS = (
    PRIMARY,
    "mixed_common",
    "moved",
    "common",
    "small_common",
    "mixed_small_common",
    "skirt_common",
    "skirt_moved",
)


def family(data):
    ambiguous = 0
    both_conflict = 0
    both_fit = 0
    for record in data:
        identity = min(record["outside_identity"]) >= R.P.GROUPS
        correction = min(record["outside_candidate"]) >= R.P.GROUPS
        both_conflict += int(identity and correction)
        both_fit += int(not identity and not correction)
        ambiguous += int(
            min(record["outside_candidate"])
            < R.P.GROUPS
            <= max(record["outside_candidate"])
        )
    return dict(
        activated=len(data),
        both_contradicted=both_conflict,
        neither_contradicted=both_fit,
        conditional_conflict=ambiguous,
    )


def difference(after, before, *, effects):
    restored = after["accepted"] & ~before["accepted"]
    new = after["inaccurate"] & ~before["inaccurate"]
    true = after["true"] & ~before["true"]
    wrong = after["false"] & ~before["false"]
    return dict(
        recovered_true=int(true.sum()),
        added_false=int(wrong.sum()),
        newly_inaccurate=int(new.sum()),
        newly_accurate=int((restored & ~after["inaccurate"]).sum()),
        recovered_true_indices=np.flatnonzero(true).tolist(),
        added_false_indices=np.flatnonzero(wrong).tolist(),
        newly_inaccurate_indices=np.flatnonzero(new).tolist(),
        effects_pp=W.contrast(after, before) if effects else None,
    )


def account(central, rows, key, truth):
    source = R.original(key).central
    _, base = Z.outcomes(central, source, "history", truth)
    counts = dict(history=W.counts(base, base))
    selected = [row["observations"].get(key) for row in rows]
    data = [r["evidence"] for r in selected if r and r["evidence"] is not None]
    decisions = {}
    for name in B.VETOES:
        mask = np.array([bool(r and r["withdraw"][name]) for r in selected])
        flags = W.withdraw(mask, base)
        counts[name] = W.counts(flags, base)
        decisions[name] = flags
    if np.any(decisions["grouped"]["accepted"] & ~decisions["bounded"]["accepted"]):
        raise ValueError("a universal veto contradicted an admitted assignment")
    compare = {}
    for method, prior in (("bounded", "grouped"), ("strict_bounded", "strict")):
        compare[method] = difference(
            decisions[method], decisions[prior], effects=key in CONTRASTS
        )
    return dict(
        starts=len(rows),
        methods=counts,
        versus_fixed=compare,
        support=family(data),
    )


def group(central, rows):
    physical = [T.O.events(r, T.S.RAW) for r in central]
    truth = np.array([e["within_5"] for e in physical], bool)
    captures = sum(bool(r["observations"]) for r in rows)
    measured = [
        r["measurements"][T.S.RAW] for r in central if r["measurements"][T.S.RAW]
    ]
    return dict(
        starts=len(rows),
        captures=captures,
        original_packets_checked=captures * len(R.A.CASES),
        supplemental_packets=captures * len(R.EXTRA),
        transfer={k: sum(e[k] for e in physical) for k in T.O.EVENTS},
        stops=dict(
            Counter(
                r["reason"] or r["ledger"] or r["phase"]
                for r in measured
                if not r["verified"]
            )
        ),
        post_contact=sum(bool(r["added_contact"]) for r in measured),
        conditions={k: account(central, rows, k, truth) for k in R.CASES},
    )


def report(args, inputs, bank):
    groups, archives = {}, {}
    for part in T.G.TEST:
        central, previous, identity = R.previous(args, part, inputs)
        rows, receipt = R.load(
            args.archive, part, identity, central, previous, bank, args.pilot
        )
        archives[part] = dict(peripheral=identity, bounded=receipt)
        groups[part] = group(central, rows)
    return dict(
        format="bounded-angular-report-v1",
        scope="synthetic",
        approval=False,
        pilot=args.pilot,
        survey=R.Y.ISSUED,
        width=bank.plan.width,
        offsets=B.OFFSETS,
        primary=PRIMARY,
        archives=archives,
        groups=groups,
        score=digest(Path(__file__).read_bytes()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    R.arguments(p)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    inputs = R.A.Inputs.load(args.model, args.pilot)
    bank = B.Bank.build(inputs.cameras, inputs.plans[R.P.PRIMARY])
    data = report(args, inputs, bank)
    print(save(args.report, canonical(data) + b"\n", args.verify))
    for part, g in data["groups"].items():
        print(part, g["transfer"], g["original_packets_checked"])
        if part == "negative":
            continue
        for key in CONTRASTS:
            m = g["conditions"][key]["methods"]
            print(
                key,
                [
                    (
                        m[v]["true"],
                        m[v]["false"],
                        m[v]["inaccurate"],
                        m[v]["false_holds"],
                    )
                    for v in ("history", *B.VETOES)
                ],
            )


if __name__ == "__main__":
    main()
