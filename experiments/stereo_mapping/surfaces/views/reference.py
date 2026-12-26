"""Test sparse-reference ambiguity on new simulated past-only maps with known truth."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from stereo_odometry import motion
from ... import quarry
from ...patches import inference, match
from . import cart, compare, fit

TERRAIN = (4211, 4219, 4231, 4241, 4253)
OFFSETS = (0, 21, 42, 63)
SOURCES = ("uniform", "truth", "proxy")


def score(view, truth, labels, seed, index):
    hits = np.flatnonzero(view.mapped.support)
    all_indices = np.arange(len(hits))
    projected_truth = truth.ravel()[hits]
    full = cart.check(view, all_indices, projected_truth)
    if any(full["fixed"][k] != item for k, item in full["matched"].items()):
        raise ValueError("inconsistent full-view ranking")
    i, j = inference.intersect(hits, labels)
    scores = {"full": full}
    for number, group in enumerate(cart.GROUPS):
        use = labels.strict[j] if number else np.ones(len(j), bool)
        positions = i[use]
        rng = np.random.default_rng([78419, seed, index, number])
        random = np.sort(rng.choice(all_indices, len(positions), replace=False))
        scores[group + "_uniform"] = cart.check(view, random, projected_truth[random])
        scores[group + "_truth"] = cart.check(
            view, positions, projected_truth[positions]
        )
        scores[group + "_proxy"] = cart.check(view, positions, labels.disparity[j[use]])
    return scores


def trial(seed, models):
    if seed not in TERRAIN:
        raise ValueError("unexpected reference terrain")
    rows = []
    history = []
    for index, _, pair, reference in quarry.frames(seed):
        if index in OFFSETS:
            history = []
        if index - cart.COUNT not in OFFSETS:
            if len(history) < cart.COUNT:
                history.append(pair)
            continue
        row = dict(first=index - cart.COUNT, target=index)
        try:
            result = cart.forecast(history, pair.left, models)
        except motion.Lost as error:
            rows.append(dict(**row, status="lost", reason=str(error)))
            continue
        if result is None:
            rows.append(dict(**row, status="empty"))
            continue
        view = result[0]
        # Hold both the true surface and actual simulated right out of the forecast.
        labels = match.reciprocal(pair)
        data = score(view, reference.right_d, labels, seed, index)
        rows.append(dict(**row, status="ok", **data))
    if [row["first"] for row in rows] != list(OFFSETS):
        raise ValueError("incomplete synthetic windows")
    return rows


def summarize(rows):
    valid = [r for r in rows if r["status"] == "ok"]
    names = ["full"] + [
        group + "_" + source for group in cart.GROUPS for source in SOURCES
    ]
    return dict(
        statuses=dict(Counter(row["status"] for row in rows)),
        measurements={k: cart.subset([r[k] for r in valid]) for k in names},
    )


def decision(sites, pooled):
    if set(sites) != set(TERRAIN):
        raise ValueError("incomplete matched sites")

    def compare_screen(source):
        scores = {}
        for k, data in (*sites.items(), ("all", pooled)):
            d = data["measurements"]
            if not d[source]["count"] or not d["full"]["count"]:
                return dict(passed=False, reason="empty measurement")
            full, sampled = d["full"]["fixed"], d[source]["fixed"]
            scores[k] = {}
            for method in ("prior", "view"):
                a, b = full[method]["bad"], sampled[method]["bad"]
                if a is None or b is None:
                    return dict(passed=False, reason="empty acceptance")
                scores[k][method] = (a, b)

        def same_direction(item):
            prior, view = item["prior"], item["view"]
            return bool(np.sign(prior[0] - view[0]) == np.sign(prior[1] - view[1]))

        aggregate = scores["all"]
        close = {
            method: abs(a - b) <= max(0.0025, a * 0.20)
            for method, (a, b) in aggregate.items()
        }
        matching = sum(same_direction(scores[k]) for k in TERRAIN)
        agrees = same_direction(aggregate)
        return dict(
            passed=all(close.values()) and matching >= 4 and agrees,
            within_tolerance=close,
            matching_direction=matching,
            pooled_direction=agrees,
        )

    screens = {group: compare_screen(group + "_proxy") for group in cart.GROUPS}
    return dict(use_proxy=all(r["passed"] for r in screens.values()), screens=screens)


def run(study):
    models, key = fit.load(study)
    folder = study / "views"
    original = (folder / "decision.json").read_bytes()
    if parse(original) != compare.evidence(study, key):
        raise ValueError("changed held view comparison")
    data = {}
    sites = {}
    for seed in TERRAIN:
        rows = trial(seed, models)
        sites[seed] = summarize(rows)
        data[str(seed)] = dict(rows=rows, summary=sites[seed])
        print("site", seed, sites[seed]["statuses"], flush=True)
    pooled = summarize([r for record in data.values() for r in record["rows"]])
    report = dict(
        model=key,
        held=digest(original),
        code={
            Path(filename).name: digest(Path(filename).read_bytes())
            for filename in (
                __file__,
                cart.__file__,
                match.__file__,
                inference.__file__,
                Path(__file__).parent / "REFERENCE.md",
            )
        },
        sites=data,
        pooled=pooled,
        decision=decision(sites, pooled),
    )
    seal(folder / "reference.json", canonical(report))
    print(report["decision"])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    run(parser.parse_args().study)


if __name__ == "__main__":
    main()
