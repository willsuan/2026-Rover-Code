"""Paired comparison of original and additional observed pickup positions."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
from grasp_revisit import score as earlier
from rover_replay.records import canonical, digest
from . import archive as A

CONTRASTS = (
    ("first", "alternate"),
    ("balance", "first"),
    ("first", "adaptive"),
    ("alternate", "height"),
)


def describe(rows, *, full=False):
    if not rows:
        raise ValueError("no scenes")
    observations = [r["outcomes"] for r in rows]
    methods = {}
    for name in A.B.METHODS:
        values = [r[name] for r in observations]
        accepted = [v for v in values if v["proposed"]]
        complete = [v for v in values if v["verified"]]
        methods[name] = dict(
            proposed=len(accepted),
            withheld=len(rows) - len(accepted),
            verified=len(complete),
            wrong=sum(v["wrong_tool"] for v in values),
            wrong_after_landing=sum(v["wrong_tool"] for v in accepted),
            simulated=sum(v["mechanical"] for v in values),
            contact=sum(v["unintended_contact"] for v in values),
            loss=sum(v.get("reason") == "lost_grip" for v in values),
            visible_miss=sum(v["visible"] is False for v in values),
            held=dict(Counter(v["outcome"] for v in values if not v["proposed"])),
            failures=dict(
                Counter(
                    v.get("witness_reason") or v.get("reason") or "other"
                    for v in accepted
                    if not v["verified"]
                )
            ),
            error_m=earlier.measured([v["error_m"] for v in complete]),
            peak_n=earlier.measured(
                [v["peak_n"] for v in accepted if v.get("peak_n") is not None]
            ),
            load_nm=earlier.measured(
                [v["load_nm"] for v in accepted if v.get("load_nm") is not None]
            ),
        )
    out = dict(
        n=len(rows),
        status=dict(Counter(r["status"] for r in rows)),
        methods=methods,
        search=dict(sum((Counter(r["counts"]) for r in rows), Counter())),
        extra_sections=sum(r["counts"].get("available", 0) > 0 for r in rows),
    )
    if full:
        out["effects"] = {
            k + "_minus_" + v: {
                field: earlier.paired(observations, k, v, field)
                for field in (
                    "verified",
                    "proposed",
                    "unintended_contact",
                    "wrong_tool",
                )
            }
            for k, v in CONTRASTS
        }
        out["inspect"] = [
            dict(
                scene=r["scene"],
                capture=r["capture"],
                status=r["status"],
                collisions=[
                    k for k, v in r["outcomes"].items() if v["unintended_contact"]
                ],
                slips=[
                    k
                    for k, v in r["outcomes"].items()
                    if v.get("reason") == "lost_grip"
                ],
                wrong=[k for k, v in r["outcomes"].items() if v["wrong_tool"]],
            )
            for r in rows
            if any(
                v["unintended_contact"]
                or v.get("reason") == "lost_grip"
                or v["wrong_tool"]
                for v in r["outcomes"].values()
            )
        ]
    return out


def group(rows):
    def subset(field):
        return {
            k: describe([v for v in rows if v["scene"][field] == k])
            for k in sorted({r["scene"][field] for r in rows})
        }

    return dict(
        all=describe(rows, full=True), cases=subset("case"), styles=subset("style")
    )


def report(root, models, rule, pilot):
    keys = {}
    cases = {"stress": [], "solid": [], "small": [], "negative": []}
    seen = set()
    frames = set()
    for part in A.PARTS:
        rows, keys[part] = A.load(root, part, models, rule, pilot)
        for r in rows:
            seed = r["scene"]["seed"]
            if seed == 49560006 or seed in seen or r["capture"] in frames:
                raise ValueError("duplicate or development example")
            seen.add(seed)
            frames.add(r["capture"])
        cases["stress" if part in A.STRESS else part].extend(rows)
    groups = {k: group(v) for k, v in cases.items()}
    return dict(
        format="grip-search-results-1",
        scope="synthetic",
        pilot=pilot,
        inputs=keys,
        models=models.profiles,
        threshold=rule.key,
        code={
            k: digest(p.read_bytes())
            for k, p in (
                ("paired", Path(earlier.__file__)),
                ("evaluation", Path(__file__)),
            )
        },
        resamples=earlier.REPEATS,
        groups=groups,
        primary=groups["stress"]["all"]["effects"]["first_minus_alternate"]["verified"],
    )


def main():
    p = A.arguments()
    p.add_argument("output", type=Path)
    a = p.parse_args()
    doc = report(a.root, *A.inputs(a), a.pilot)
    print(A.R.save(a.output, canonical(doc) + b"\n", a.verify), doc["primary"])


if __name__ == "__main__":
    main()
