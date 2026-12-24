"""Count complete deliveries and failure modes separately for every policy."""

from __future__ import annotations
from collections import Counter
import argparse
from pathlib import Path
import numpy as np
from rover_replay.records import canonical, digest
from . import archive as A, recording, policy as P

REPEATS = 4000


def paired(rows, method, reference="current", key="verified"):
    values = np.array([int(r[method][key]) - int(r[reference][key]) for r in rows])
    if not len(values):
        raise ValueError("no matched attempts")
    rng = np.random.default_rng(918179)
    # Keep memory bounded on the largest paired comparisons.
    estimates = np.concatenate(
        [
            values[rng.integers(len(values), size=(100, len(values)))].mean(1)
            for _ in range(REPEATS // 100)
        ]
    )
    return dict(
        gains=int((values > 0).sum()),
        losses=int((values < 0).sum()),
        mean=float(values.mean()),
        interval95=np.quantile(estimates, [0.025, 0.975]).tolist(),
    )


def measured(values):
    if not values:
        return None
    if not np.isfinite(values).all():
        raise ValueError("non-finite transfer measurement")
    q = np.percentile(values, [50, 95, 100]).tolist()
    return dict(n=len(values), median=q[0], p95=q[1], maximum=q[2])


def summary(rows):
    if not rows:
        raise ValueError("empty comparison")

    def method(name):
        entries = [r[name] for r in rows]
        attempted = [r for r in entries if r["proposed"]]
        verified = [r for r in entries if r["verified"]]
        return dict(
            proposed=len(attempted),
            verified=len(verified),
            abstained=len(entries) - len(attempted),
            reasons=dict(Counter(r["outcome"] for r in entries)),
            stops=dict(
                Counter(
                    r.get("witness_reason") or r.get("reason") or "no_witness"
                    for r in attempted
                    if not r["verified"]
                )
            ),
            attempts_with_physics=sum(r["mechanical"] for r in entries),
            wrong=sum(r["wrong_tool"] for r in entries),
            contact=sum(r["unintended_contact"] for r in entries),
            off_strip=sum(r["visible"] is False for r in entries),
            loss=sum(r.get("reason") == "lost_grip" for r in entries),
            repeats=sum(r["frames"] == 9 for r in entries),
            extra_capture_ms=float(np.mean([80 * (r["frames"] == 9) for r in entries])),
            effort_n=measured(
                [r["peak_n"] for r in attempted if r.get("peak_n") is not None]
            ),
            torque_nm=measured(
                [r["load_nm"] for r in attempted if r.get("load_nm") is not None]
            ),
            verified_error_m=measured([r["error_m"] for r in verified]),
        )

    return dict(
        n=len(rows),
        methods={k: method(k) for k in P.POLICIES},
        effects={k: paired(rows, k) for k in P.POLICIES[1:]},
        extra_over_fine=paired(rows, "adaptive", "fine"),
        fine_over_longer=paired(rows, "adaptive", "longer"),
    )


def report(data):
    out = [v["outcomes"] for v in data]

    def by(field):
        return {
            label: summary([v["outcomes"] for v in data if v["scene"][field] == label])
            for label in sorted({v["scene"][field] for v in data})
        }

    def flagged(outcomes):
        return any(
            v["unintended_contact"]
            or v["wrong_tool"]
            or v["visible"] is False
            or v.get("reason") == "lost_grip"
            for v in outcomes.values()
        ) or (outcomes["current"]["verified"] and not outcomes["adaptive"]["verified"])

    return dict(
        all=summary(out),
        cases=by("case"),
        styles=by("style"),
        labels=by("label"),
        examine=[v["scene"] for v in data if flagged(v["outcomes"])],
    )


def compile_results(root, models, pilot):
    keys = {}
    seen = set()
    groups = {"standard": [], "stress": [], "negative": []}
    for k in A.PARTS:
        data, keys[k] = A.load(root, k, models, pilot=pilot)
        for row in data:
            if row["scene"]["seed"] in seen:
                raise ValueError("reused scene")
            seen.add(row["scene"]["seed"])
        tag = "negative" if k in A.WRONG else "stress" if k == A.STRESS else "standard"
        groups[tag].extend(data)
    sections = {k: report(values) for k, values in groups.items()}
    return dict(
        format="grasp-revisit-results-1",
        scope="synthetic",
        pilot=pilot,
        experiments=keys,
        source=digest(Path(__file__).read_bytes()),
        models=models.profiles,
        resamples=REPEATS,
        primary=sections["standard"]["all"]["effects"]["adaptive"],
        groups=sections,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("head", "surface", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    models = recording.Models.load(args.head, args.surface)
    result = compile_results(args.root, models, args.pilot)
    print(
        recording.save(args.out, canonical(result) + b"\n", args.verify),
        result["primary"],
    )


if __name__ == "__main__":
    main()
