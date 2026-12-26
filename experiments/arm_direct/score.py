"""Compare camera-only commands to the frozen baselines on all requests."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from active_grasp import summary
from arm_futures import command_resolution, command_score
from grasp_revisit import recording as R
from rover_replay.records import canonical, digest

from . import study as S

PAIRS = (
    ("projected", "state"),
    ("projected_geometry", "analytic"),
    ("projected", "projected_geometry"),
    ("state", "analytic"),
    ("state", "fused"),
    ("projected", "inverse"),
    ("projected", "latent"),
    ("projected", "analytic"),
    ("inverse", "latent"),
    ("inverse", "fused"),
    ("inverse", "analytic"),
    ("point", "projected"),
    ("strict", "projected"),
    ("strict", "point"),
)


def paired(rows, events, errors, candidate, control):
    deltas = events[candidate].astype(float) - events[control]
    rates = {}
    incidents = []
    for i, k in enumerate(S.T.EVENTS):
        rates[k] = summary.estimate(deltas[:, i])
        if k in (
            "wrong_tool",
            "mechanical_refusal",
            "lost",
            "unintended_contact",
            "other_failure",
        ):
            for j in np.flatnonzero(deltas[:, i]):
                key = candidate if deltas[j, i] > 0 else control
                value = S.result(rows[j], key) or {}
                incidents.append(
                    dict(
                        index=rows[j]["index"],
                        event=k,
                        change="new" if key == candidate else "prevented",
                        reason=value.get("reason"),
                        obstacle_hit=value.get("obstacle_hit"),
                    )
                )
    pairs = [
        a - b
        for a, b in zip(errors[candidate], errors[control], strict=True)
        if a is not None and b is not None
    ]
    changed = sum(
        (S.result(row, candidate) or {}).get("transfer")
        != (S.result(row, control) or {}).get("transfer")
        for row in rows
    )
    return dict(
        **rates,
        incidents=incidents,
        changed=changed,
        both_verified=len(pairs),
        error_mm=summary.estimate(pairs, percent=False) if pairs else None,
    )


def score(rows):
    matrix = np.stack([S.vector(row) for row in rows])
    events = {k: matrix[:, i] for i, k in enumerate(S.METHODS)}
    methods, errors = {}, {}
    for k in S.METHODS:
        scores = dict(zip(S.T.EVENTS, events[k].sum(0).tolist(), strict=True))
        values = [S.result(row, k) or {} for row in rows]
        errors[k] = [v.get("error_mm") for v in values]
        scores.update(
            mechanical=sum(v.get("mechanical", False) for v in values),
            vetoes=sum(S.withheld(row, k) for row in rows),
            error_mm=command_score.describe([x for x in errors[k] if x is not None]),
            decisions=dict(
                Counter(v["reason"] for v in values if v and not v["verified"])
            ),
        )
        methods[k] = scores

    forecasts = {}
    for k in S.R.MODES:
        prediction, scales = [], []
        routes = Counter()
        search = Counter()
        for row in rows:
            if not row["observed"]:
                continue
            a = row["observed"][k]
            routes[a["route"]] += 1
            search[a["search"]] += 1
            outcome = S.result(row, k)
            if outcome and outcome["verified"]:
                prediction.append(
                    float(
                        np.linalg.norm(np.subtract(a["expected_mm"], outcome["xy_mm"]))
                    )
                )
                if a["radius_mm"] is not None:
                    scales.append(a["radius_mm"])
        forecasts[k] = dict(
            routes=dict(routes),
            search=dict(search),
            forecast_error_mm=command_score.describe(prediction),
            radius_mm=command_score.describe(scales),
            covered=sum(a <= b for a, b in zip(prediction, scales, strict=True))
            if scales
            else None,
        )
    trials = [v for row in rows for v in S.all_results(row)]
    return dict(
        starts=len(rows),
        original=dict(Counter(row["reference"]["status"] for row in rows)),
        methods=methods,
        forecasts=forecasts,
        unique=dict(
            total=len(trials),
            additional=sum(len(row["additional"]) for row in rows),
            **{
                k: sum(v[k] for v in trials)
                for k in ("verified", "lost", "mechanical", "unintended_contact")
            },
        ),
        precision=command_resolution.summarize(errors),
        paired_pp={
            a + "_minus_" + b: paired(rows, events, errors, a, b) for a, b in PAIRS
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    S.arguments(p)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    bundle = S.Readers.load()
    archives, groups = {}, {}
    seen = set()
    for part in S.T.SIZES:
        rows, archives[part] = S.load(a.root, part, bundle, a.pilot)
        n = len(seen)
        seen.update(row["reference"]["capture"] for row in rows)
        if len(seen) != n + len(rows):
            raise ValueError("repeated observation")
        groups[part] = score(rows)
        print(
            part,
            {
                k: [v[q] for q in ("within_5", "verified", "holds")]
                for k, v in groups[part]["methods"].items()
            },
        )
    doc = dict(
        format="camera-projection-score-v1",
        scope="synthetic",
        approval=False,
        pilot=a.pilot,
        groups=groups,
        archives=archives,
        profile=S.E.PROFILE,
        source=[
            digest(Path(p).read_bytes())
            for p in (__file__, command_resolution.__file__, command_score.__file__)
        ],
    )
    print(R.save(a.output, canonical(doc) + b"\n", a.verify))


if __name__ == "__main__":
    main()
