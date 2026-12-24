"""Keep the frozen seven-plan decisions and re-count contacts at both rates."""

from __future__ import annotations
import argparse
import io
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, natural, parse, seal
from terrain_forecast import corpus
from terrain_forecast.decisions import cost, choose, CENTER, GOALS
from .impact import review


def masks(data):
    groups = natural(data["groups"], 1, 50000)
    rows = data["records"]
    if (
        len(rows) != 3 * groups
        or data["outcomes"] != groups * 3 * 7
        or data["summary"] != review(rows)
    ):
        raise ValueError("impact ledger")
    endpoint = np.zeros((groups, 3, 7), bool)
    integrated = endpoint.copy()
    for k, r in enumerate(rows):
        i, s = divmod(k, 3)
        if r["index"] != i or r["branch"] != s:
            raise ValueError("impact order")
        for event in r["events"]:
            j = natural(event["plan"], 0, 6)
            if integrated[i, s, j]:
                raise ValueError("repeated contact")
            integrated[i, s, j] = True
            endpoint[i, s, j] = event["sampled_ms"] is not None
    return endpoint, integrated


def recount(terrain, preview, impact, score):
    data = parse(impact)
    split = data["split"]
    signature = corpus.catalog(terrain, split)[2]
    cache = parse((preview / split / "manifest.json").read_bytes())
    if (
        data["source"] != signature
        or data["threshold_n"] != 1
        or split not in ("ranking", "combined")
    ):
        raise ValueError("impact lineage")
    frozen = parse((score / "report.json").read_bytes())
    saved = (score / "paths.npz").read_bytes()
    token = digest((preview / split / "manifest.json").read_bytes())
    if (
        frozen["archive"] != digest(saved)
        or frozen["inputs"][split]["manifest"] != token
        or frozen["goals"] != GOALS.tolist()
        or cache["recipe"]["source"] != signature
    ):
        raise ValueError("choice lineage")
    sampled, fine = masks(data)
    results = {}
    with np.load(io.BytesIO(saved), allow_pickle=False) as a:
        old = a[split + "_contact"].any(-1).reshape(sampled.shape)
        if not np.array_equal(sampled, old):
            raise ValueError("different baseline event flags")
        for k, scores in frozen["results"][split]["ranking"].items():
            key = split + "_" + k
            chosen = a[key + "_choice"]
            if k == "center":
                expected = np.full((*sampled.shape[:2], len(GOALS)), CENTER)
            else:
                predicted = a[key][:, -1].reshape(*sampled.shape, 3)
                expected = choose(cost(predicted))
            if not np.array_equal(chosen, expected):
                raise ValueError("forecast or choice changed")
            counts = []
            for mask in (sampled, fine):
                contact = np.take_along_axis(mask, chosen, axis=-1)
                counts.append(
                    dict(
                        straight=int(contact[:, :, 0].sum()),
                        offset=int(contact[:, :, 1:].sum()),
                    )
                )
            if any(scores[j]["counts"]["contact"] != v for j, v in counts[0].items()):
                raise ValueError("decision count mismatch")
            results[k] = dict(endpoint=counts[0], integrated=counts[1])
    return dict(
        impact=digest(impact),
        archive=frozen["archive"],
        groups=data["groups"],
        counts=results,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("terrain", "preview", "impact", "score", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    result = recount(a.terrain, a.preview, a.impact.read_bytes(), a.score)
    raw = canonical(result)
    if a.verify:
        if a.out.read_bytes() != raw:
            raise ValueError("changed contact counts")
    else:
        seal(a.out, raw)
    print(raw.decode())


if __name__ == "__main__":
    main()
