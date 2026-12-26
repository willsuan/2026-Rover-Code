"""Post-evaluation geometry and sensitivity checks, with no model selection."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, parse, seal

from ... import quarry
from ..consensus import queries
from . import DEPTHS, METHODS, TEST, compare


def reference(truth):
    if truth.ndim != 2 or not np.isfinite(truth).all() or np.any(truth < 0):
        raise ValueError("invalid geometry reference")
    positive = truth[truth > 0]
    if not len(positive):
        raise ValueError("no finite surfaces")
    cap = min(quarry.CAMERA.span, 96) - 1.5
    return dict(
        finite=len(positive),
        peak_disparity=float(positive.max()),
        nearest_m=compare.FB / float(positive.max()),
        above_direct_range=int(np.sum(positive >= cap)),
        closer_than_raster=int(np.sum(positive >= compare.FB / 0.1)),
        reference_png_clipped=int(np.sum(positive > 65535 / 256)),
    )


def spread(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("need multiple finite sites")
    means = (values.sum() - values) / (len(values) - 1)
    return dict(
        median=float(np.median(values)),
        omit_low=float(means.min()),
        omit_high=float(means.max()),
    )


def sensitivity(sites):
    rates = {
        k: np.asarray([s["rankings"][k]["p30"]["failure"] for s in sites])
        for k in METHODS
    }
    return dict(
        primary={k: spread(v) for k, v in rates.items()},
        paired_primary_gain={
            k: spread(v - rates["path"]) for k, v in rates.items() if k != "path"
        },
        disparity={k: spread([s["depth"][k]["pixels"] for s in sites]) for k in DEPTHS},
        failure={k: spread([s["depth"][k]["failure"] for s in sites]) for k in DEPTHS},
    )


def run(study):
    decision = compare.validate(study)
    folder = study / "visibility"
    reports = []
    for seed in TEST:
        report = parse((folder / f"site-{seed}.json").read_bytes())
        if not report["queries"]:
            raise ValueError("missing camera summary")
        terrain = quarry.terrain(seed)
        requests = {q.index: q for q in queries.requested(terrain, np.eye(4))}
        for item in report["queries"]:
            request = requests[item["index"]]
            _, truth = quarry.picture(terrain, quarry.CAMERA, request.pose)
            if int(np.sum(truth >= compare.FB / 2)) != item["all_near"]:
                raise ValueError("different inspection geometry")
            values = reference(truth)
            reports.append(dict(seed=seed, index=item["index"], **values))
            print(
                seed,
                item["index"],
                round(values["nearest_m"], 4),
                values["above_direct_range"],
                values["closer_than_raster"],
                flush=True,
            )
    sites = [
        parse((folder / f"site-{seed}.json").read_bytes())["summary"] for seed in TEST
    ]
    doc = dict(
        purpose="Post-evaluation camera distances and site sensitivity",
        decision=digest(canonical(decision)),
        queries=reports,
        **sensitivity(sites),
    )
    seal(folder / "diagnostic.json", canonical(doc))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    run(parser.parse_args().study)


if __name__ == "__main__":
    main()
