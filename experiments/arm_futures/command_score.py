"""Report one request per start, preserving unattempted and failed trials."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from active_grasp import summary
from grasp_revisit import recording as R
from rover_replay.records import canonical, digest
from . import command_trial as T, continuous as P, trial

TARGETS = ("within_5", "within_10", "verified", "unintended_contact", "lost")
PAIRS = (
    ("inverse", "latent"),
    ("analytic", "bank"),
    ("fused", "bank_fused"),
    ("latent", "bank_latent"),
    ("inverse", "bank"),
    ("latent", "bank"),
    ("inverse", "analytic"),
    ("latent", "analytic"),
    ("fused", "analytic"),
    ("direct", "analytic"),
    ("residual", "analytic"),
    ("inverse", "fused"),
    ("latent", "fused"),
    ("latent", "direct"),
    ("latent", "residual"),
    ("inverse", "direct"),
)


def describe(values):
    if not values:
        return None
    x = np.asarray(values, float)
    if not np.isfinite(x).all():
        raise ValueError("non-finite diagnostic")
    return dict(
        n=len(values),
        mean=float(x.mean()),
        p50=float(np.median(x)),
        p95=float(np.quantile(x, 0.95)),
    )


def compare(rows, candidate, base, events):
    changes = {}
    for k in TARGETS:
        j = T.EVENTS.index(k)
        delta = events[candidate][:, j].astype(float) - events[base][:, j]
        changes[k] = summary.estimate(delta)
    adverse = []
    for key in ("unintended_contact", "lost", "mechanical_refusal", "other_failure"):
        j = T.EVENTS.index(key)
        for i in np.flatnonzero(events[candidate][:, j] != events[base][:, j]):
            new = events[candidate][i, j]
            case = T.outcome(rows[i], candidate if new else base)
            adverse.append(
                dict(
                    seed=rows[i]["scene"]["seed"],
                    event=key,
                    change="new" if new else "prevented",
                    reason=case["reason"],
                    hit=case["obstacle_hit"],
                )
            )
    return dict(
        **changes,
        adverse=adverse,
        different=sum(
            row["status"] == "selected"
            and row["choices"][candidate]["index"] != row["choices"][base]["index"]
            for row in rows
        ),
    )


def coverage(rows):
    errors, radii = [], []
    for row in rows:
        if row["status"] != "selected":
            continue
        v = T.outcome(row, "fused")
        d = row["choices"]["fused"]
        if not v["verified"] or "radius_mm" not in d:
            continue
        endpoint = np.array(row["axes"]) @ v["landing"] * 1000
        pred = endpoint + row["center_mm"] + d["correction_mm"]
        errors.append(float(np.linalg.norm(v["xy_mm"] - pred)))
        radii.append(d["radius_mm"])
    return dict(
        covered=int((np.array(errors) <= np.array(radii)).sum()),
        n=len(errors),
        actual_error_mm=describe(errors),
        radius_mm=describe(radii),
    )


def stats(rows, key, events):
    values = [v for row in rows if (v := T.outcome(row, key)) is not None]
    out = dict(zip(T.EVENTS, events.sum(0).tolist(), strict=True))
    out.update(
        mechanical=sum(v["mechanical"] for v in values),
        error_mm=describe([v["error_mm"] for v in values if v["verified"]]),
        completed_ms=describe(
            [
                v["elapsed_ms"]
                for v in values
                if v["verified"] and v["elapsed_ms"] is not None
            ]
        ),
        failures=dict(Counter(v["reason"] for v in values if not v["verified"])),
    )
    if key in P.FLEXIBLE:
        options = [row["choices"][key] for row in rows if row["status"] == "selected"]
        out["screen"] = dict(
            n=len(options),
            unsupported=sum(v["checked"] == 0 for v in options),
            blocked=sum(v["fraction"] == 0 and v["checked"] > 0 for v in options),
            partial=sum(0 < v["fraction"] < 1 for v in options),
            full=sum(v["fraction"] == 1 for v in options),
            radial_clip=sum(
                v["checked"] > 0 and bool(np.linalg.norm(v["raw_mm"]) > P.RADIUS_MM)
                for v in options
            ),
        )
    return out


def report(rows):
    y = np.stack([T.vector(row) for row in rows])
    groups = {k: y[:, i] for i, k in enumerate(P.METHODS)}
    rollouts = [v for row in rows for v in row["rollouts"]]
    return dict(
        starts=len(rows),
        statuses=dict(Counter(r["status"] for r in rows)),
        early=dict(
            Counter(
                r["rollouts"][0]["reason"] for r in rows if r["status"] == "interrupted"
            )
        ),
        fixed_alternatives=sum(
            r["status"] == "selected" and r["fixed_options"] >= 2 for r in rows
        ),
        unique_trials=dict(
            total=len(rollouts),
            mechanical=sum(v["mechanical"] for v in rollouts),
            **{
                k: sum(v[k] for v in rollouts)
                for k in ("verified", "unintended_contact", "lost")
            },
        ),
        methods={k: stats(rows, k, groups[k]) for k in P.METHODS},
        paired_pp={a + "_minus_" + b: compare(rows, a, b, groups) for a, b in PAIRS},
        fused_uncertainty=coverage(rows),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    trial.arguments(p)
    p.add_argument("policies", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    b, models = T.read(a)
    archives, groups = {}, {}
    captures = set()
    for part in T.SIZES:
        rows, archives[part] = T.load(a.root, part, b, models, a.pilot)
        count = len(captures)
        captures.update(r["capture"] for r in rows)
        if len(captures) != count + len(rows):
            raise ValueError("duplicate release observation")
        groups[part] = report(rows)
        print(
            part,
            {
                k: [
                    v[j]
                    for j in (
                        "within_5",
                        "within_10",
                        "verified",
                        "unintended_contact",
                        "lost",
                    )
                ]
                for k, v in groups[part]["methods"].items()
            },
        )
    doc = dict(
        format="continuous-release-score-v1",
        scope="synthetic",
        approval=False,
        pilot=a.pilot,
        models=models.key,
        archives=archives,
        groups=groups,
        source=digest(Path(__file__).read_bytes()),
    )
    print(R.save(a.output, canonical(doc) + b"\n", a.verify))


if __name__ == "__main__":
    main()
