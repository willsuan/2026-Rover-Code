"""Show matched release gains, regressions and failures after offline scoring."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2 as cv

from . import bias, bias_report, learn, replay, score, trial


def examples(root, b, policies, models, pilot):
    """Display extreme threshold changes and first failures on different starts."""
    names = ("recovery", "regression", "after_departure", "early_failure", "held")
    pool = {key: [] for key in names}
    for part in ("matched", "appearance"):
        dataset = learn.Dataset.read(root, part, b, pilot)
        obs = dataset.observations
        goals, choices, _ = bias_report.rankings(obs, models, policies)
        old, new = (
            score.event_rates(dataset.rows, choices[k], goals)[1]
            for k in ("geometry", "fused")
        )
        for i, row in enumerate(dataset.rows):

            def add(kind, weight, marker):
                picks = {key: int(x[i, marker]) for key, x in choices.items()}
                value = (
                    part,
                    i,
                    int(marker),
                    kind,
                    row,
                    obs.select(slice(i, i + 1)),
                    picks,
                )
                pool[kind].append((weight, value))

            if not row["rollouts"]:
                add("held", 0.0, 0)
                continue
            if row["prefix"] is None:
                first = row["rollouts"][0]
                if first["unintended_contact"] or first["lost"]:
                    add("early_failure", 0.0, 0)
                continue
            for j, (x, y) in enumerate(zip(old[i], new[i], strict=True)):
                if y <= 5 < x:
                    add("recovery", float(x - y), j)
                elif x <= 5 < y:
                    add("regression", float(y - x), j)
            if any(not v["verified"] for v in row["rollouts"]):
                failed = next(
                    (
                        j
                        for j, selected in enumerate(choices["fused"][i])
                        if not row["rollouts"][selected]["verified"]
                    ),
                    None,
                )
                add("after_departure", float(failed is not None), failed or 0)
    used = set()
    for key in names:
        for _, item in sorted(pool[key], key=lambda d: -d[0]):
            if item[:2] not in used:
                used.add(item[:2])
                yield item
                break


def main():
    p = argparse.ArgumentParser(description=__doc__)
    trial.arguments(p)
    p.add_argument("policies", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    learn.configure()
    b = trial.readers(a)
    cv.setNumThreads(0)
    policies = learn.Policies.read(a.policies, b.key, a.pilot)
    models, meta, key = bias.load(a.policies, b.key, a.pilot)
    bias_report.validate(meta, policies)
    entries = []
    for case in examples(a.root, b, policies, models, a.pilot):
        entry = replay.episode(
            a.output, b, policies, a.pilot, case, a.verify, correction=(models, key)
        )
        print(entry, flush=True)
        entries.append(entry)
    print(replay.publish(a.output, entries, a.verify))


if __name__ == "__main__":
    main()
