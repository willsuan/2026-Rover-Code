"""Whole-scene comparisons of additional exclusions during placement."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
from grasp_revisit import score as paired
from rover_replay.records import canonical, digest
from . import transfer as T

CONTRASTS = (
    ("range", "first"),
    ("range_both", "range"),
    ("range_both", "height"),
    ("region", "first"),
    ("range", "region"),
    ("range", "temporal"),
    ("color", "range"),
    ("color_both", "range_both"),
    ("temporal_both", "temporal"),
)


def summary(rows, full=False):
    if not rows:
        raise ValueError("empty cohort")
    outcomes = [x["outcomes"] for x in rows]
    result = {}
    for k in T.L.METHODS:
        y = [d[k] for d in outcomes]
        counts = {name: sum(x[name] for x in y) for name in T.EVENTS}
        result[k] = dict(
            **counts,
            withheld=len(rows) - counts["proposed"],
            parts=dict(
                Counter(x["obstacle_hit"]["part"] for x in y if x["unintended_contact"])
            ),
            reasons=dict(Counter(x["outcome"] for x in y if not x["proposed"])),
            failures=dict(
                Counter(
                    x.get("witness_reason") or x.get("reason") or "no_witness"
                    for x in y
                    if x["proposed"] and not x["verified"]
                )
            ),
            verified_error_m=paired.measured(
                [x["error_m"] for x in y if x["verified"]]
            ),
            roll_nm=paired.measured(
                [x["load_nm"] for x in y if x.get("load_nm") is not None]
            ),
            force_n=paired.measured(
                [x["peak_n"] for x in y if x.get("peak_n") is not None]
            ),
        )
    table = dict(
        n=len(rows),
        stages=dict(Counter(r["stage"] for r in rows)),
        selected_before_veto=sum(r["initial_selection"] for r in rows),
        methods=result,
    )
    if full:
        table["effects"] = {
            k + "_minus_" + v: {
                field: paired.paired(outcomes, k, v, field)
                for field in ("unintended_contact", "verified", "proposed", "lost")
            }
            for k, v in CONTRASTS
        }
        table["investigate"] = [
            dict(
                scene=r["scene"],
                capture=r["capture"],
                parent=r["parent"],
                veto=r["veto"],
                cells=r["cells"],
                hits={
                    k: x["obstacle_hit"]
                    for k, x in r["outcomes"].items()
                    if x["unintended_contact"]
                },
                slipped=[k for k, x in r["outcomes"].items() if x["lost"]],
            )
            for r in rows
            if any(
                v["lost"] or v["unintended_contact"] or v["wrong_tool"]
                for v in r["outcomes"].values()
            )
        ]
    return table


def group(rows):
    def parts(field):
        return {
            v: summary([r for r in rows if r["scene"][field] == v])
            for v in sorted({r["scene"][field] for r in rows})
        }

    return dict(all=summary(rows, True), style=parts("style"), layout=parts("case"))


def report(root, readers, pilot):
    cases = {"small": [], "stress": [], "solid": [], "negative": []}
    seeds = set()
    photos = set()
    keys = {}
    for part in T.SIZES:
        rows, keys[part] = T.load(root, part, readers, pilot)
        for row in rows:
            seed = row["scene"]["seed"]
            if (
                seed in seeds
                or row["capture"] in photos
                or seed in (49560006, 75045003, 75045006)
            ):
                raise ValueError("overlapping observation")
            seeds.add(seed)
            photos.add(row["capture"])
        cases["small" if part in T.SMALL else part].extend(rows)
    groups = {k: group(v) for k, v in cases.items()}
    return dict(
        format="surface-transfer-results-1",
        scope="synthetic",
        pilot=pilot,
        inputs=keys,
        threshold=readers[2].key,
        height=readers[1].key,
        models=readers[0].profiles,
        source=digest(Path(__file__).read_bytes()),
        paired=digest(Path(paired.__file__).read_bytes()),
        groups=groups,
        resamples=paired.REPEATS,
        primary=groups["small"]["all"]["effects"]["range_minus_first"][
            "unintended_contact"
        ],
    )


def main():
    p = T.arguments()
    p.add_argument("output", type=Path)
    a = p.parse_args()
    doc = report(a.root, T.L.readers(a, demo=a.pilot), a.pilot)
    print(T.R.save(a.output, canonical(doc) + b"\n", a.verify), doc["primary"])


if __name__ == "__main__":
    main()
