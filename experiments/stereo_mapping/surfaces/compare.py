"""Evaluate completed maps from novel poses. Never replace a rejected foreground."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, seal
from study_io.opencv import serial
from .. import quarry, quality
from . import CUTOFF, RETAIN, TEST, fit, scan


def confidence(surface, models):
    return dict(
        raw=surface.points[:, 4],
        vote=surface.features[:, -1],
        **{name: model.predict(surface.features) for name, model in models.items()},
    )


def retained(score, count):
    if not 0 <= count <= len(score) or not np.isfinite(score).all():
        raise ValueError("invalid ray ranking")
    keep = np.zeros(len(score), bool)
    if count:
        keep[np.argpartition(-score, count - 1)[:count]] = True
    return keep


def gates(mapped, confidence, selected):
    """Freeze every mask on valid hits before seeing any query answer."""
    ids = mapped.winner[mapped.support]
    values = {k: v[ids] for k, v in confidence.items()}
    count = int(len(ids) * RETAIN)
    masks = {key: retained(scores, count) for key, scores in values.items()}
    masks["full"] = np.ones(len(ids), bool)
    masks["raw30"] = values["raw"] >= 0.30
    masks["selected95"] = values[selected] >= CUTOFF
    return masks, values[selected]


def counts(mapped, masks, probability, truth, unseen):
    hit = mapped.support
    actual = truth[hit]
    hidden = unseen[hit]
    good = quality.good(mapped.disparity[hit], actual)
    if np.any(unseen & (truth <= 0)):
        raise ValueError("sky cannot be a hidden finite surface")
    outcomes = {}
    for method, accepted in masks.items():
        outcomes[method] = dict(
            accepted=int(accepted.sum()),
            wrong=int((accepted & ~good).sum()),
            sky=int((accepted & (actual <= 0)).sum()),
            unseen_accepted=int((accepted & hidden).sum()),
            unseen_wrong=int((accepted & hidden & ~good).sum()),
        )
    return dict(
        pixels=truth.size,
        unseen=int(unseen.sum()),
        hits=int(hit.sum()),
        squared=float(np.sum((probability - good) ** 2, dtype=float)),
        outcomes=outcomes,
    )


def ratio(a, b):
    return a / b if b else None


def summarize(rows):
    if not rows:
        raise ValueError("empty view set")

    def total(key):
        return sum(r[key] for r in rows)

    pixels, unseen, hits = total("pixels"), total("unseen"), total("hits")
    methods = {}
    for method in rows[0]["outcomes"]:

        def sum_for(key):
            return sum(r["outcomes"][method][key] for r in rows)

        accepted = sum_for("accepted")
        methods[method] = dict(
            coverage=accepted / pixels,
            bad=ratio(sum_for("wrong"), accepted),
            false_sky=ratio(sum_for("sky"), accepted),
            unseen_accepted=ratio(sum_for("unseen_accepted"), unseen),
            unseen_wrong=ratio(sum_for("unseen_wrong"), unseen),
        )
    return dict(
        pixels=pixels,
        unseen=unseen,
        hits=hits,
        brier=ratio(total("squared"), hits),
        methods=methods,
    )


def trial(seed, models, selected):
    if seed not in TEST:
        raise ValueError("unexpected evaluation terrain")
    surface, reference = scan.reconstruct(seed, labels=True)
    trust = confidence(surface, models)
    field = quarry.terrain(seed)
    rows = []
    for query in scan.requested(reference.poses):
        mapped = scan.render(surface, query.camera_from_map)
        masks, probability = gates(mapped, trust, selected)
        _, truth = quarry.picture(field, quarry.CAMERA, query.pose)
        hidden = scan.unseen(truth, reference, query.pose)
        row = counts(mapped, masks, probability, truth, hidden)
        rows.append(dict(index=query.index, offset_m=query.offset, **row))
    return dict(
        seed=seed, count=len(surface.points), views=rows, summary=summarize(rows)
    )


def decision(sites, selected):
    if set(sites) != set(TEST):
        raise ValueError("incomplete terrain set")
    if any(not record["unseen"] or not record["hits"] for record in sites.values()):
        return dict(prefer_learned=False, reason="insufficient coverage")
    means = {
        key: {
            metric: float(
                np.mean([site["methods"][key][metric] for site in sites.values()])
            )
            for metric in ("bad", "unseen_wrong", "unseen_accepted", "coverage")
        }
        for key in ("raw", "vote", "logistic", "nonlinear")
    }

    def improves(item, metric):
        return item[selected][metric] < min(item["raw"][metric], item["vote"][metric])

    wins = sum(improves(site["methods"], "bad") for site in sites.values())
    passed = wins >= 4 and improves(means, "bad") and improves(means, "unseen_wrong")
    return dict(means=means, wins=wins, prefer_learned=passed)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    out = parser.parse_args().directory
    opencv = serial()
    models, selected, key = fit.load(out)
    summaries = {}
    hashes = []
    for seed in TEST:
        result = trial(seed, models, selected)
        raw = canonical(dict(model=key, selected=selected, opencv=opencv, **result))
        seal(out / f"site-{seed}.json", raw)
        hashes.append(digest(raw))
        summaries[seed] = result["summary"]
        print(
            "terrain",
            seed,
            result["count"],
            summaries[seed]["methods"][selected],
            flush=True,
        )
    recommendation = decision(summaries, selected)
    seal(
        out / "decision.json",
        canonical(dict(model=key, selected=selected, sites=hashes, **recommendation)),
    )
    print(recommendation, flush=True)


if __name__ == "__main__":
    main()
