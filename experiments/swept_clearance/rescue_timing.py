"""Time full paired preflight including any conditional second search."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from rover_replay.records import canonical, digest, parse, seal
from . import drive, rescue_study as study, timing


def describe(times, labels):
    if len(labels) == 0:
        return None
    median = np.median(np.asarray(times), axis=1) * 1e-6
    result = dict(requests=len(labels))
    for i, clock in enumerate(("wall", "thread_cpu")):
        x = median[:, i]
        result[clock] = dict(
            p50_ms=float(np.median(x)),
            p95_ms=float(np.percentile(x, 95)),
            p99_ms=float(np.percentile(x, 99)),
            worst_ms=float(x.max()),
            worst_id=labels[x.argmax()],
        )
    return result


def run(bank, root, source, repeats):
    report = parse(source)
    if (
        report["format"] != "swept-rescue-results-1"
        or report["gate"] != bank.key
        or not 1 <= repeats <= 10
        or (not report["pilot"] and repeats != 3)
    ):
        raise ValueError("expected matching score and timing procedure")
    records = []
    for name in study.PILOT if report["pilot"] else study.BLOCKS:
        repo = study.survey_store(bank, root, name)
        if repo.inventory()[1] != report["sources"][name]["screen"]:
            raise ValueError("changed sensor inputs")
        for row, raw in repo.read():
            i = row["index"]
            c, _ = drive.previous.S.course(repo.recipe["seed"], repo.recipe["part"], i)
            records.append((f"{name}/{i}", c.route, raw, row))

    def measure(route, raw, ref):
        start = timing.stamp()
        plans, decision = study.evaluate(bank, route, raw["origin"], raw["pair"])
        end = timing.stamp()
        if ref != study.describe(ref["index"], plans, decision):
            raise ValueError("changed timed policy")
        return np.subtract(end, start)

    for _, route, raw, row in records[:8]:
        measure(route, raw, row)
    times = {label: [] for label, *_ in records}
    for j in range(repeats):
        for label, route, raw, row in records[:: -1 if j % 2 else 1]:
            times[label].append(measure(route, raw, row))
    subsets = {
        "all": list(times),
        "triggered": [k for k, _, _, r in records if r["choices"]],
        "searched": [k for k, _, _, r in records if r["search"]["candidates"]],
    }
    if (
        len(subsets["triggered"]) != report["combined"]["triggered"]
        or len(subsets["searched"]) != report["combined"]["reruns"]
    ):
        raise ValueError("changed timing population")
    return dict(
        format="swept-rescue-timing-1",
        scope="synthetic",
        pilot=report["pilot"],
        repeats=repeats,
        score=digest(source),
        script=digest(Path(__file__).read_bytes()),
        groups={
            k: describe([times[label] for label in labels], labels)
            for k, labels in subsets.items()
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    study.arguments(p)
    p.add_argument("score", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    data = (
        canonical(
            run(study.Study.open(args), args.out, args.score.read_bytes(), args.repeats)
        )
        + b"\n"
    )
    seal(args.report, data)
    print(digest(data))


if __name__ == "__main__":
    main()
