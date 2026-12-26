"""Apply the color consistency check to already selected grips, without retries."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv

from grasp_revisit import recording as R
from grip_depth import pair_review
from grip_search import choose as B
from rover_replay.records import canonical, digest, parse

from . import bundles, contrast, policy as P

PARENTS = ("baseline", "guarded", "stationary", "learned")
RULES = {
    "appearance": ("guarded", "appearance"),
    "corroborated": ("guarded", "corroborated"),
    "all_sites": ("stationary", "corroborated"),
    "smoothed": ("learned", "corroborated"),
    "smoothed_forward": ("learned", "corroborated"),
}
METHODS = (*PARENTS, *RULES)
CHECKS = ("appearance", "corroborated")


def cutoffs(samples, *, pilot=False):
    if any(
        set(s) != set(CHECKS)
        or any(type(v) is not float for v in s.values())
        or not 0 <= s["appearance"] <= s["corroborated"] < 1000
        for s in samples
    ):
        raise ValueError("invalid paired color scores")
    if len(samples) < (8 if pilot else 100):
        raise ValueError("insufficient color calibration")
    rank = (9 * (len(samples) + 1) + 9) // 10
    if not pilot and rank > len(samples):
        raise ValueError("unavailable threshold")
    return {
        key: sorted(s[key] for s in samples)[min(rank, len(samples)) - 1]
        for key in CHECKS
    }


def identity():
    return dict(
        format="paired-color-limit-v1",
        scope="synthetic",
        readers=bundles.KEY,
        algorithm=digest(Path(contrast.__file__).read_bytes()),
        selection=digest(Path(P.__file__).read_bytes()),
        screen=digest(Path(__file__).read_bytes()),
    )


def limits(path, *, pilot=False):
    raw = path.read_bytes()
    doc = parse(raw)
    if (
        canonical(doc) + b"\n" != raw
        or doc["pilot"] is not pilot
        or doc["count"] != (32 if pilot else 384)
        or doc["first"] != (1281001000 if pilot else 1281000000)
        or len(doc["scores"]) > doc["count"]
        or any(doc[k] != v for k, v in identity().items())
        or doc["thresholds"] != cutoffs(doc["scores"], pilot=pilot)
    ):
        raise ValueError("unmatched paired color thresholds")
    validate(doc["thresholds"])
    return doc["thresholds"], digest(raw)


def measure(pair, rgb, z, decisions):
    scores = dict.fromkeys(decisions)
    try:
        evidence = contrast.observe(pair, rgb, z)
    except ValueError:
        return scores
    for k, d in decisions.items():
        if d.proposed:
            try:
                scores[k] = evidence.corridor(d.choice.pick.chosen)
            except ValueError:
                pass
    return scores


def verdict(d, scores, rule, thresholds, *, rear=False):
    if d.frames != 9 or not d.proposed:
        return d
    if rear and B.shift(d.choice.pick) < 0:
        return B.decline(d, "rearward")
    if scores is None:
        return B.decline(d, "paired_support")
    if not (0 <= scores[rule] <= thresholds[rule]):
        return B.decline(d, "paired_veto")
    return d


@dataclass(frozen=True)
class Confirmation:
    decisions: dict
    scores: dict
    prior: P.Result

    def __post_init__(self):
        if set(self.decisions) != set(METHODS) or set(self.scores) != set(PARENTS):
            raise ValueError("missing color comparison")
        for k, (source, _) in RULES.items():
            d = self.decisions[k]
            base = self.decisions[source]
            if (
                d.frames != base.frames
                or (d.proposed or base.frames == 5 or not base.proposed)
                and d != base
            ):
                raise ValueError("veto cannot change a grip")


def validate(thresholds):
    if set(thresholds) != set(CHECKS) or any(
        type(v) is not float or not 0 < v < 1000 for v in thresholds.values()
    ):
        raise ValueError("unusable paired color thresholds")


def single(spec, rgb, z, bundle, thresholds):
    """Skip the more permissive ablations for a single recorded review."""
    validate(thresholds)
    prior = P.inspect(
        spec, rgb, z, bundle.readers, bundle.model, bundle.limits, only="guarded"
    )
    d = prior.decisions["guarded"]
    score = None
    if d.frames == 9 and d.proposed:
        score = measure(R.prepare(spec, rgb, z).final, rgb, z, {"guarded": d})[
            "guarded"
        ]
    selected = verdict(d, score, "corroborated", thresholds)
    return dict(**prior.decisions, corroborated=selected), score


def inspect(spec, rgb, z, bundle, thresholds):
    validate(thresholds)
    prior = P.inspect(spec, rgb, z, bundle.readers, bundle.model, bundle.limits)
    values = {k: prior.decisions[k] for k in PARENTS}
    scores = dict.fromkeys(PARENTS)
    if any(d.frames == 9 and d.proposed for d in values.values()):
        scores = measure(R.prepare(spec, rgb, z).final, rgb, z, values)
    for k, (source, metric) in RULES.items():
        values[k] = verdict(
            values[source],
            scores[source],
            metric,
            thresholds,
            rear=k == "smoothed_forward" and not values["baseline"].proposed,
        )
    return Confirmation(values, scores, prior)


def main():
    cv.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("thresholds", type=Path)
    p.add_argument("capture", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    t, key = limits(a.thresholds)
    source = a.capture / "capture.json"
    if source.stat().st_size > 100000:
        raise ValueError("capture metadata size")
    raw = source.read_bytes()
    spec = parse(raw)
    rgb, z = pair_review.read_arrays(
        a.capture / "frames.npz", spec["sha256"], extended=True
    )
    decisions, scores = single(spec, rgb, z, bundles.load(), t)
    doc = dict(
        format="paired-color-review-v1",
        scope="offline-diagnostic",
        approval=False,
        source=spec["source"],
        run=spec["run_id"],
        input=digest(raw),
        thresholds=key,
        limits=t,
        scores=scores,
        decisions={k: R.describe(v) for k, v in decisions.items()},
    )
    print(
        R.save(a.output, canonical(doc) + b"\n", a.verify),
        doc["decisions"]["corroborated"]["outcome"],
    )


if __name__ == "__main__":
    main()
