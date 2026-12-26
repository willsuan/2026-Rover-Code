"""Same-mask evaluation of close inspection geometry on new synthetic scenes."""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, seal
from stereo_odometry import motion
from ... import quality, quarry
from ...cpu import predict
from .. import scan
from . import CANDIDATES, METHODS, TEST, COUNT, fit, observations, queries, rays

FB = quarry.CAMERA.baseline_m * quarry.CAMERA.f_px
REGIONS = ("near", "far", "finite")
ERRORS = ("pixels", "failure", "cm", "over5cm")


@dataclass(frozen=True)
class Forecast:
    coarse: scan.Projection
    evidence: rays.Evidence
    sites: rays.Proposals
    estimates: dict
    elapsed: dict

    def image(self, method):
        result = self.coarse.disparity.copy()
        result.ravel()[self.sites.indices] = self.estimates[method]
        if (
            not np.array_equal(result > 0, self.coarse.support)
            or not np.isfinite(result).all()
        ):
            raise ValueError("changed support or nonfinite disparity")
        return result


def forecast(maps, pose, models):
    start = predict.timestamp()
    original = scan.render(maps.coarse, pose)
    raster = predict.timestamp()
    evidence = rays.intersections(maps, original, pose)
    search = predict.timestamp()
    proposals = rays.propose(original, evidence)
    mixture = predict.timestamp()
    learned = models["learned"].predict(proposals.data)
    done = predict.timestamp()
    estimates = {k: proposals.data[:, j] for j, k in enumerate(CANDIDATES)}
    estimates.update(
        learned=learned, **{"global": models["global"].predict(proposals.data)}
    )
    elapsed = dict(
        coarse=predict.duration(start, raster),
        sources=predict.duration(raster, search),
        proposal=predict.duration(search, mixture),
        filter=predict.duration(mixture, done),
        query=predict.duration(start, done),
    )
    return Forecast(original, evidence, proposals, estimates, elapsed)


def measure(result, truth):
    """The target is visible for the first time. Every denominator is shared."""
    if (
        truth.shape != result.coarse.disparity.shape
        or np.any(truth < 0)
        or not np.isfinite(truth).all()
    ):
        raise ValueError("invalid query reference")
    hit = result.coarse.support
    finite = truth > 0
    close = truth >= FB / 2
    masks = dict(near=close, far=finite & ~close, finite=finite)
    row = dict(
        size=truth.size,
        hits=int(hit.sum()),
        sky=int((hit & ~finite).sum()),
        close_candidates=len(result.evidence.indices),
        eligible=len(result.sites.indices),
        regions={
            name: dict(
                visible=int(area.sum()),
                supported=int((area & hit).sum()),
                eligible=int(area.ravel()[result.sites.indices].sum()),
                estimates={},
            )
            for name, area in masks.items()
        },
    )
    for method in METHODS:
        disparity = result.image(method)
        for name, area in masks.items():
            where = area & hit
            estimate, target = disparity[where], truth[where]
            cm = 100 * FB * np.abs(1 / estimate - 1 / target)
            row["regions"][name]["estimates"][method] = dict(
                pixels=float(np.abs(estimate - target).sum(dtype=float)),
                failure=int((~quality.good(estimate, target)).sum()),
                cm=float(cm.sum(dtype=float)),
                over5cm=int((cm > 5).sum()),
            )
    return row


def summarize(rows):
    result = {}
    for region in REGIONS:
        group = [row["regions"][region] for row in rows]
        seen = sum(r["visible"] for r in group)
        hit = sum(r["supported"] for r in group)
        selected = sum(r["eligible"] for r in group)
        estimators = {
            method: {
                error: sum(r["estimates"][method][error] for r in group) / hit
                if hit
                else None
                for error in ERRORS
            }
            for method in METHODS
        }
        result[region] = dict(
            visible=seen,
            supported=hit,
            eligible=selected,
            coverage=hit / seen if seen else None,
            estimates=estimators,
        )
    totals = {
        key: sum(r[key] for r in rows)
        for key in ("size", "hits", "sky", "close_candidates", "eligible")
    }
    return dict(regions=result, **totals)


def decide(sites):
    if set(sites) != set(TEST):
        raise ValueError("incomplete close-up study")
    if not all(item["regions"]["near"]["supported"] for item in sites.values()):
        return dict(
            prefer_learned=False, prefer_front=False, reason="missing close surfaces"
        )

    def estimate(item, region, method, metric):
        return item["regions"][region]["estimates"][method][metric]

    means = {
        region: {
            method: {
                metric: float(
                    np.mean(
                        [
                            estimate(site, region, method, metric)
                            for site in sites.values()
                        ]
                    )
                )
                for metric in ERRORS
            }
            for method in METHODS
        }
        for region in ("near", "finite")
    }
    close = means["near"]
    whole = means["finite"]
    wins = {
        control: sum(
            estimate(site, "near", "learned", "pixels")
            < estimate(site, "near", control, "pixels")
            for site in sites.values()
        )
        for control in ("coarse", "front")
    }
    criteria = dict(
        best_mae=all(
            close["learned"]["pixels"] < close[k]["pixels"] for k in METHODS[:-1]
        ),
        sites=min(wins.values()) >= 4,
        failure=all(
            close["learned"]["failure"] <= close[k]["failure"]
            for k in ("coarse", "median")
        ),
        all_finite=whole["learned"]["pixels"] <= whole["coarse"]["pixels"],
    )
    front = all(
        close["front"][metric] < close[control][metric]
        for control in ("coarse", "median")
        for metric in ("pixels", "failure")
    )
    return dict(
        prefer_learned=all(criteria.values()),
        prefer_front=front,
        checks=criteria,
        wins=wins,
        means=means,
    )


def evaluate(seed, models):
    if seed not in TEST:
        raise ValueError("unexpected evaluation seed")
    start = predict.timestamp()
    rows = []
    times = []
    lost = None
    try:
        maps, poses = observations.reconstruct(seed, COUNT)
    except motion.Lost as error:
        lost = str(error)
    elapsed = predict.duration(start, predict.timestamp())
    if lost is None:
        field = quarry.terrain(seed)
        for query in queries.requested(field, poses[0]):
            result = forecast(maps, query.camera_from_map, models)
            _, truth = quarry.picture(field, quarry.CAMERA, query.pose)
            rows.append(dict(index=query.index, **measure(result, truth)))
            times.append(dict(index=query.index, **result.elapsed))
            del result
    report = dict(
        seed=seed,
        failed_map=lost,
        unscored=3 - len(rows),
        queries=rows,
        summary=summarize(rows),
    )
    return report, dict(map=elapsed, queries=times)


def run(output):
    models, key = fit.load(output)
    code = digest(Path(__file__).read_bytes())
    sites, hashes = {}, []
    for seed in TEST:
        report, times = evaluate(seed, models)
        raw = canonical(dict(model=key, code=code, **report))
        seal(output / f"site-{seed}.json", raw)
        seal(
            output / f"site-{seed}-time.json",
            canonical(dict(measurements=digest(raw), **times)),
        )
        hashes.append(digest(raw))
        sites[seed] = report["summary"]
        near = sites[seed]["regions"]["near"]
        print(
            "site",
            seed,
            len(report["queries"]),
            near["supported"],
            {
                k: near["estimates"][k]["pixels"]
                for k in ("coarse", "median", "front", "learned")
            },
            flush=True,
        )
    decision = decide(sites)
    seal(output / "decision.json", canonical(dict(model=key, sites=hashes, **decision)))
    print({k: v for k, v in decision.items() if k != "means"}, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
