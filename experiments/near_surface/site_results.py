"""Whole-scene regrasp counts and comparisons on independent load transfers."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from rover_replay.records import canonical, digest
from grasp_revisit import score as paired
from . import site_archive as A, screen, landing, transfer
from grasp_revisit import recording

CONTRASTS = (
    ("color_search", "color_both"),
    ("range_search", "range_both"),
    ("temporal_search", "temporal_both"),
    ("color_search", "color"),
    ("color_search", "range_search"),
    ("color_search", "temporal_search"),
    ("raised_search", "color_search"),
    ("raised", "color"),
    ("raised_search", "raised"),
)


def summary(rows, full=False):
    if not rows:
        raise ValueError("no site trials")
    actions = [x["outcomes"] for x in rows]
    result = {}
    for k in A.H.METHODS:
        items = [a[k] for a in actions]
        result[k] = dict(
            **{v: sum(d[v] for d in items) for v in A.EVENTS},
            strikes=dict(
                Counter(
                    d["obstacle_hit"]["part"] for d in items if d["unintended_contact"]
                )
            ),
            declined=dict(Counter(d["outcome"] for d in items if not d["proposed"])),
            reasons=dict(
                Counter(
                    d["witness_reason"] or d["reason"] or "not_confirmed"
                    for d in items
                    if d["proposed"] and not d["verified"]
                )
            ),
            error_m=paired.measured([d["error_m"] for d in items if d["verified"]]),
            force_n=paired.measured(
                [d["peak_n"] for d in items if d["peak_n"] is not None]
            ),
            load_nm=paired.measured(
                [d["load_nm"] for d in items if d["load_nm"] is not None]
            ),
        )
    doc = dict(
        n=len(rows), methods=result, stage=dict(Counter(x["stage"] for x in rows))
    )
    if full:
        doc["effects"] = {
            a + "_minus_" + b: {
                key: paired.paired(actions, a, b, key)
                for key in ("verified", "proposed", "unintended_contact", "lost")
            }
            for a, b in CONTRASTS
        }
        doc["searches"] = {
            k: dict(
                attempted=sum(x["attempts"][k] > 0 for x in rows),
                evaluated=sum(x["attempts"][k] for x in rows),
                vetoed=sum(x["veto"].get(k, False) for x in rows),
            )
            for k in screen.METHODS
        }
        doc["review"] = [
            dict(
                scene=x["scene"],
                capture=x["capture"],
                veto=x["veto"],
                attempts=x["attempts"],
                hits={
                    m: v["obstacle_hit"]
                    for m, v in x["outcomes"].items()
                    if v["unintended_contact"]
                },
                lost=[m for m, v in x["outcomes"].items() if v["lost"]],
            )
            for x in rows
            if any(
                d["unintended_contact"] or d["lost"] or d["wrong_tool"]
                for d in x["outcomes"].values()
            )
        ]
    return doc


def group(rows):
    def by(field):
        return {
            v: summary([x for x in rows if x["scene"][field] == v])
            for v in sorted({x["scene"][field] for x in rows})
        }

    return dict(all=summary(rows, True), style=by("style"), layout=by("case"))


def report(root, readers, pilot):
    inputs = {}
    groups = {"small": [], "stress": [], "solid": [], "negative": []}
    seeds = set()
    digests = set()
    for part in A.PARTS:
        rows, inputs[part] = A.load(root, part, readers, pilot)
        for row in rows:
            seed = row["scene"]["seed"]
            if seed in seeds or row["capture"] in digests:
                raise ValueError("duplicate scene")
            digests.add(row["capture"])
            seeds.add(seed)
        groups["small" if part in transfer.SMALL else part].extend(rows)
    result = {k: group(v) for k, v in groups.items()}
    return dict(
        format="observed-sites-results-1",
        scope="synthetic",
        pilot=pilot,
        inputs=inputs,
        groups=result,
        resamples=paired.REPEATS,
        models=readers[0].profiles,
        threshold=readers[2].key,
        height=readers[1].key,
        source=digest(Path(__file__).read_bytes()),
        paired=digest(Path(paired.__file__).read_bytes()),
        primary=result["small"]["all"]["effects"]["color_search_minus_color_both"][
            "verified"
        ],
    )


def main():
    p = transfer.arguments()
    p.add_argument("output", type=Path)
    a = p.parse_args()
    doc = report(a.root, landing.readers(a), a.pilot)
    print(recording.save(a.output, canonical(doc) + b"\n", a.verify), doc["primary"])


if __name__ == "__main__":
    main()
