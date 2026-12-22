"""Evaluate the paired head model and stereo support separately from the plant."""

from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import math
from pathlib import Path
import time

import numpy as np

from rover_replay.records import canonical, digest, seal
from . import guard_trial
from .active import decide
from .head_data import capture, TRAIN_TOOLS, HELD_TOOLS
from .head_observer import HeadObserver
from .scene import DISTORTIONS


def init(models, surface, head):
    global classifier
    guard_trial.init(models, surface)
    classifier = HeadObserver(head)


def review(seed, style, label, cover, registered):
    raw, key = guard_trial.first_usable(seed, style, label, cover)
    pair, truth = zip(
        *(
            capture(seed, label, style, k, cover, registered=registered)
            for k in range(2)
        )
    )
    start = time.perf_counter_ns()
    choice = decide(pair, classifier, guard_trial.surface)
    us = (time.perf_counter_ns() - start) / 1000.0
    evidence = asdict(choice)
    evidence.pop("pick")
    candidate = raw[1]
    return candidate, choice.pick, key, truth, dict(**evidence, selection_us=us)


def trial(job):
    seed, style, negative, cover, physics, registered = job
    baseline, paired, key, truth, proposal = review(
        seed, style, "pick", cover, registered
    )
    wrong_base, wrong_pair, _, _, control = review(
        seed, style, negative, cover, registered
    )
    row = dict(
        seed=seed,
        style=style,
        negative=negative,
        cover=cover,
        identity=proposal,
        control=control,
    )
    sim = {}
    # Only now may the evaluator use masks or physical parameters.
    for name, pick, refs, wrong in (
        ("baseline", baseline, key, wrong_base),
        ("paired", paired, truth, wrong_pair),
    ):
        result = dict(accepted=bool(pick), wrong_tool=bool(wrong))
        row[name] = result
        if pick:
            reading = pick.chosen
            result.update(
                visible=refs[reading.index].hit(reading.pixel),
                pixel=reading.pixel,
                score=pick.score,
                index=reading.index,
                shifted=reading != pick.anchor,
            )
            if physics:
                if pick not in sim:
                    sim[pick] = guard_trial.simulate(seed, style, key[0], pick)
                result["simulation"] = sim[pick]
    return row


def decide_policy(row, method):
    first, second = row["baseline"], row["paired"]
    if method == "only":
        return second
    if method == "recover":
        selected = first if first["accepted"] else second
    else:
        raise ValueError("method")
    return dict(selected, wrong_tool=first["wrong_tool"] or second["wrong_tool"])


def report(rows, physics):
    methods = {}
    for method in ("only", "recover"):
        items = [
            dict(
                style=r["style"], baseline=r["baseline"], guard=decide_policy(r, method)
            )
            for r in rows
        ]
        methods[method] = guard_trial.report(items, physics)
    return dict(
        methods=methods,
        reasons={
            k: Counter(r[k]["reason"] for r in rows) for k in ("identity", "control")
        },
        selection_p95_ms=float(
            np.percentile([r["identity"]["selection_us"] for r in rows], 95) / 1000.0
        ),
    )


def jobs(seed, per, held, cover, physics, registered=False):
    labels = HELD_TOOLS if held else TRAIN_TOOLS
    rng = np.random.default_rng(seed)
    for i, style in enumerate(DISTORTIONS):
        order = rng.permutation(labels * math.ceil(per / len(labels)))
        for k in range(per):
            yield seed + i * 10000 + k, style, str(order[k]), cover, physics, registered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "surface", "head", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--per-style", type=int, default=64)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--cover", action="store_true")
    parser.add_argument("--held", action="store_true")
    parser.add_argument("--physics", action="store_true")
    parser.add_argument("--registered", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 12 or not 1 <= args.per_style <= 2000 or args.seed < 0:
        parser.error("sweep bounds")
    settings = jobs(
        args.seed, args.per_style, args.held, args.cover, args.physics, args.registered
    )
    rows = []
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=init,
        initargs=(args.models, args.surface, args.head),
    ) as pool:
        for row in pool.map(trial, settings, chunksize=2):
            rows.append(row)
            if len(rows) % 100 == 0:
                print(len(rows), flush=True)
    meta = dict(
        scope="synthetic-paired-head",
        seed=args.seed,
        cover=args.cover,
        physics=args.physics,
        registered=args.registered,
        held=args.held,
        models_sha256=digest((args.models / "models.json").read_bytes()),
        head_sha256=digest((args.head / "head.json").read_bytes()),
        guard_sha256=digest((args.surface / "surface.json").read_bytes()),
    )
    summary = report(rows, args.physics)
    seal(args.output, canonical(dict(**meta, **summary, rows=rows)) + b"\n")
    print(canonical(summary).decode())


if __name__ == "__main__":
    main()
