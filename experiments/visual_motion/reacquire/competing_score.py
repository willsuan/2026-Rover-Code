"""Pair competing peaks by physical draw, never by appearance count."""

from __future__ import annotations

import argparse
from pathlib import Path

from rover_replay.records import canonical, digest, seal
from study_io import opencv
from . import compare_wide as base, model, patterns, periodic, stress


def retained(case):
    base.check(case)
    reason = case["retained_reason"]
    if reason != case["reason"] and not (
        case["reason"] == "" and reason == "local_support"
    ):
        raise ValueError("changed baseline refusal")
    if reason != "local_support":
        return case
    estimates = case["estimates"]
    error = case["error"]
    updated = dict(
        case,
        reason=reason,
        estimates=dict(estimates, checked=estimates["selected"]),
        error=dict(error, checked=error["selected"]),
    )
    base.check(updated)
    return updated


def summarize(rows, views):
    updated = []
    motions = set()
    for row in rows:
        cases = row["appearances"]
        paths = {
            canonical([x["motion"], x["truth"], x["estimates"]["prior"]])
            for x in cases.values()
        }
        if set(cases) != set(views) or len(paths) != 1 or paths & motions:
            raise ValueError("unpaired or repeated motion")
        motions.update(paths)
        updated.append(dict(appearances={k: retained(x) for k, x in cases.items()}))
    return dict(
        original=base.summarize(rows, views),
        retained=base.summarize(updated, views),
        appearances={
            k: dict(
                original=base.summarize(rows, [k]),
                retained=base.summarize(updated, [k]),
            )
            for k in views
        },
    )


def stress_groups(prefix, reader, pilot):
    groups = {k: [] for k in stress.screen.SETS}
    sources = []
    for part in range(2):
        rows, key = base.study(prefix, part, reader, pilot)
        sources.append(key)
        seed = (stress.PILOTS if pilot else stress.SEEDS)[part]
        for row in rows:
            views = row["appearances"]
            changes = {k for k, c in views.items() if not c["reason"]}
            if changes:
                for k, x in stress.render(seed, row["draw"]):
                    if k not in changes:
                        continue
                    new = periodic.save(x, reader)
                    reason = new.pop("retained_reason")
                    if canonical(views[k]) != canonical(new):
                        raise ValueError("changed original decision")
                    views[k]["retained_reason"] = reason
            for k in set(views) - changes:
                views[k]["retained_reason"] = views[k]["reason"]
            groups[row["group"]].append(row)
    if len({r["draw"]["physics"] for rows in groups.values() for r in rows}) != sum(
        len(g) for g in groups.values()
    ):
        raise ValueError("nonunique sampled drives")
    return {k: summarize(rows, stress.VIEWS) for k, rows in groups.items()}, sources


def periodic_groups(root, reader, pilot):
    records = []
    sources = []
    for part in range(periodic.PARTS):
        repo = periodic.store(root, part, reader, pilot)
        sources.append(repo.inventory()[1])
        for row, z in repo.read():
            if (
                row["draw"] != len(records)
                or not 5 <= row["anchor"] <= 26
                or row["returned"] - row["anchor"] != 9
                or any(
                    v["truth"] != z["truth"].tolist()
                    for v in row["appearances"].values()
                )
            ):
                raise ValueError("changed matched texture")
            records.append(row)
    return summarize(records, patterns.VIEWS), sources


def run(prefix, root, weights, out, *, pilot=False, verify=False):
    opencv.serial()
    reader = model.Model.load(weights, pilot=pilot)
    previous, inputs = stress_groups(prefix, reader, pilot)
    fresh, sources = periodic_groups(root, reader, pilot)
    hard = previous["hard"]["retained"]["paired"]["candidate_minus_reference"][
        "checked"
    ]
    valid = hard["interval95"][1] < 0 and fresh["retained"]["new_over80"] == 0
    blob = (
        canonical(
            dict(
                format="competing-score-1",
                scope="synthetic",
                pilot=pilot,
                eligible=valid,
                selection=reader.key,
                hard=hard,
                stress=previous,
                fresh=fresh,
                original_sources=inputs,
                new_sources=sources,
                scoring=digest(Path(__file__).read_bytes()),
                comparison=digest(Path(base.__file__).read_bytes()),
            )
        )
        + b"\n"
    )
    opencv.verify()
    if verify:
        if out.read_bytes() != blob:
            raise ValueError("different competing peak report")
    else:
        seal(out, blob)
    return digest(blob)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("prefix", "root", "weights", "out"):
        p.add_argument(name, type=Path)
    for name in ("pilot", "verify"):
        p.add_argument("--" + name, action="store_true")
    print(run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
