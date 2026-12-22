"""Exercise time alignment and non-renewal with independent virtual clock draws."""

from pathlib import Path
import argparse

from rover_replay.link import ADMITTED, BUDGETS, FAULTS, compare, rehearse
from rover_replay.records import canonical, seal


def benchmark(seed, count):
    examples = compare(seed, detail=True)["trace"]
    rows = []
    violations = []
    summary = {}
    for name, b in BUDGETS.items():
        conditions = {}
        for aligned in (False, True):
            series = [
                rehearse(seed + k, budget=b, media_bytes=ADMITTED[name], align=aligned)
                for k in range(count)
            ]
            conditions["aligned" if aligned else "limited"] = dict(
                continuous=sum(r["continued"] for r in series),
                maximum_age_ms=max(r["maximum_applied_age_ms"] for r in series),
                worst_command_p95_ms=max(r["command_p95_ms"] for r in series),
                worst_status_p95_ms=max(r["status_p95_ms"] for r in series),
                smallest_preview_count=min(r["preview_count"] for r in series),
            )
            for r in series:
                if (
                    r["stale_eligible_ms"]
                    or aligned
                    and (not r["continued"] or r["first_hold_ms"] is not None)
                ):
                    violations.append([name, r["seed"], r["fault"]])
            rows.extend(series)
        faults = [
            rehearse(seed + k, f, budget=b, media_bytes=ADMITTED[name], align=True)
            for k in range(10)
            for f in FAULTS[1:]
        ]
        for r in faults:
            if (
                not r["entered"]
                or r["stale_eligible_ms"]
                or r["unrequested_resume_ms"]
                or r["first_hold_ms"] is None
                or not 0 <= r["first_hold_ms"] - r["fault_ms"] <= 150
            ):
                violations.append([name, r["seed"], r["fault"]])
        rows.extend(faults)
        summary[name] = dict(**conditions, disruptions=len(faults))
    return dict(
        scope="model-only",
        seed=seed,
        count_per_profile=count,
        profiles=summary,
        violations=violations,
    ), dict(examples=examples, runs=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=9051)
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if not 1 <= args.count <= 1000:
        p.error("count")
    summary, detail = benchmark(args.seed, args.count)
    seal(args.output, canonical(dict(**summary, **detail)) + b"\n")
    print(canonical(summary).decode())
    if summary["violations"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
