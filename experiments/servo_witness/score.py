"""Account for misleading references, rejected good frames and timing costs."""

from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
import numpy as np

from active_grasp.summary import estimate
from optical_release import reader as R, score as S
from rover_replay.records import canonical, digest

from . import trial as T, fixture as F, tracking as J


def accepted(answer):
    return answer["reason"] == "accepted"


def condition(rows, key, truth):
    observed = [r["observed"][key] for r in rows if r["observed"]]
    counts = {}
    metrics = {}
    for method in J.METHODS:
        answers = [T.verdict(r, key, method) for r in rows]
        counts[method], flags = S.tabulate([d["state"] for d in answers], truth)
        good = np.array([accepted(d) for d in answers], bool)
        residuals = [
            r["residual_mm"][key][d["frame"]] if accepted(d) else None
            for r, d in zip(rows, answers, strict=True)
        ]
        wrong = np.array([v is not None and v > 1 for v in residuals], bool)
        flags.update(accepted=good, inaccurate=wrong)
        metrics[method] = flags
        baseline = metrics["independent"]
        rejected = baseline["accepted"] & ~good
        false_hold = rejected & ~baseline["inaccurate"]
        if (good & ~baseline["accepted"]).any() or (
            flags["confirmed"] & ~baseline["confirmed"]
        ).any():
            raise ValueError("a veto promoted a rejected reference")
        diagnostic = [v["diagnostics"][method] for v in observed]
        flags["false_hold"] = false_hold
        counts[method].update(
            reasons=dict(Counter(v["reason"] for v in answers)),
            gate_reasons=dict(Counter(v["reason"] for v in diagnostic)),
            elapsed_wait_ms=S.stats([v["wait_ms"] for v in diagnostic]),
            terminal_mm=S.stats(
                [v["terminal_mm"] for v in diagnostic if v["terminal_mm"] is not None]
            ),
            registration_mm=S.stats([v for v in residuals if v is not None]),
            accepted=int(good.sum()),
            inaccurate=int(wrong.sum()),
            inaccurate_confirmed=int((wrong & flags["confirmed"]).sum()),
            added_holds=int(rejected.sum()),
            false_holds=int(false_hold.sum()),
            lost_true=int((baseline["true"] & ~flags["true"]).sum()),
            removed_false=int((baseline["false"] & ~flags["false"]).sum()),
            false_indices=np.flatnonzero(flags["false"]).tolist(),
            false_hold_indices=np.flatnonzero(false_hold).tolist(),
        )
    paired = {
        m: {
            k: estimate(
                metrics[m][k].astype(int) - metrics["independent"][k].astype(int)
            )
            for k in ("true", "false", "missed", "accepted", "inaccurate", "false_hold")
        }
        for m in J.METHODS[1:]
    }
    return dict(captures=len(observed), methods=counts, versus_independent_pp=paired)


def group(rows):
    events = [T.O.events(r, T.RAW) for r in rows]
    totals = {k: sum(v[k] for v in events) for k in T.O.EVENTS}
    truth = np.array([v["within_5"] for v in events], bool)
    reads = [r["measurements"][T.RAW] for r in rows if r["measurements"][T.RAW]]
    projections = [
        r["projection_max_px"] for r in rows if r["projection_max_px"] is not None
    ]
    return dict(
        starts=len(rows),
        transfer=totals,
        post_contact=sum(bool(r["added_contact"]) for r in reads),
        stop_reasons=dict(
            Counter(
                r["reason"] or r["ledger"] or r["phase"]
                for r in reads
                if not r["verified"]
            )
        ),
        maximum_corner_difference_px=max(projections, default=None),
        conditions={k: condition(rows, k, truth) for k in F.CASES},
    )


def report(folder, pilot):
    b = T.O.E.Readers.load()
    profile = T.A.Profile.issued()
    groups = {}
    archives = {}
    for part in T.SIZES:
        rows, archives[part] = T.load(folder, part, b, pilot, profile)
        groups[part] = group(rows)
    return dict(
        format="held-servo-results-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        archives=archives,
        groups=groups,
        score=digest(Path(__file__).read_bytes()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    T.O.arguments(p)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    result = report(a.root, a.pilot)
    print(R.save(a.output, canonical(result) + b"\n", a.verify))
    for name, g in result["groups"].items():
        print(name, g["starts"], g["transfer"]["within_5"])
        if name == "negative":
            continue
        for key in (
            "nominal",
            "moved",
            "coupled",
            "common",
            "small",
            "noisy",
            "delay40",
        ):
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
                    for v in J.METHODS
                ],
            )


if __name__ == "__main__":
    main()
