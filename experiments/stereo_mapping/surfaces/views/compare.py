"""Measure projected trust at laterally displaced and rotated simulated viewpoints."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, parse, seal

from ... import quality, quarry
from .. import compare as disk, scan
from . import TEST, METHODS, fit, projection


def measure(view, reference, hidden):
    close = reference >= quarry.CAMERA.f_px * quarry.CAMERA.baseline_m / 2
    mapped = view.mapped
    row = disk.counts(mapped, view.masks, view.scores["view"], reference, hidden)
    hit = mapped.support
    valid = quality.good(mapped.disparity[hit], reference[hit])
    row["near"] = int(close.sum())
    for name, mask in view.masks.items():
        near = mask & close[hit]
        row["outcomes"][name].update(
            near_accepted=int(near.sum()), near_wrong=int((near & ~valid).sum())
        )
    row["score_errors"] = {
        key: float(np.sum((prediction - valid) ** 2, dtype=float))
        for key, prediction in view.scores.items()
    }
    return row


def summarize(rows):
    result = disk.summarize(rows)
    result["briers"] = {
        key: sum(r["score_errors"][key] for r in rows) / result["hits"]
        for key in METHODS
    }
    result["near"] = sum(r["near"] for r in rows)
    for key, data in result["methods"].items():
        accepted = sum(r["outcomes"][key]["near_accepted"] for r in rows)
        wrong = sum(r["outcomes"][key]["near_wrong"] for r in rows)
        data.update(
            near_accepted=disk.ratio(accepted, result["near"]),
            near_wrong=disk.ratio(wrong, result["near"]),
            near_bad=disk.ratio(wrong, accepted),
        )
    return result


def decision(sites):
    if set(sites) != set(TEST):
        raise ValueError("incomplete view map study")
    if any(not data["hits"] or not data["unseen"] for data in sites.values()):
        return dict(prefer_view=False, reason="insufficient coverage")

    def mean(values):
        return float(np.mean(values))

    methods = {
        method: {
            metric: mean(
                [record["methods"][method][metric] for record in sites.values()]
            )
            for metric in ("coverage", "bad", "unseen_wrong", "unseen_accepted")
        }
        for method in METHODS
    }
    brier = {key: mean([r["briers"][key] for r in sites.values()]) for key in METHODS}

    def better(data):
        return all(data["view"]["bad"] < data[other]["bad"] for other in METHODS[:-1])

    wins = sum(better(record["methods"]) for record in sites.values())
    checks = dict(
        lower_bad=better(methods),
        site_wins=wins >= 4,
        brier=all(brier["view"] < brier[k] for k in ("prior", "retrained")),
        unseen=all(
            methods["view"]["unseen_wrong"] <= methods[k]["unseen_wrong"]
            for k in ("prior", "retrained")
        ),
    )
    return dict(
        methods=methods,
        brier=brier,
        wins=wins,
        criteria=checks,
        prefer_view=all(checks.values()),
    )


def trial(seed, models):
    if seed not in TEST:
        raise ValueError("unexpected view site")
    surface, reference = scan.reconstruct(seed, labels=True)
    prepared = projection.prepare(surface, models)
    terrain = quarry.terrain(seed)
    rows, times = [], []
    for pose in projection.views(reference.poses):
        result = projection.predict_view(
            prepared, pose.camera_from_map, quarry.CAMERA, models["view"]
        )
        if result is None:
            raise ValueError("empty simulated view")
        times.append(dict(index=pose.index, **result.elapsed))
        _, truth = quarry.picture(terrain, quarry.CAMERA, pose.pose)
        unseen = scan.unseen(truth, reference, pose.pose)
        rows.append(
            dict(index=pose.index, offset=pose.offset, **measure(result, truth, unseen))
        )
    return dict(
        seed=seed,
        count=len(surface.points),
        rows=rows,
        summary=summarize(rows),
        additional_yaw=summarize(rows[-2:]),
    ), times


def evidence(study, key):
    """Require complete held comparisons before transferring to the cart."""
    folder = study / "views"
    source = digest(Path(__file__).read_bytes())
    summaries, identities = {}, []
    for seed in TEST:
        raw = (folder / f"site-{seed}.json").read_bytes()
        saved = parse(raw)
        if (
            saved["seed"] != seed
            or saved["model"] != key
            or saved["code"] != source
            or saved["summary"] != summarize(saved["rows"])
            or saved["additional_yaw"] != summarize(saved["rows"][-2:])
        ):
            raise ValueError("view evidence changed")
        summaries[seed] = saved["summary"]
        identities.append(digest(raw))
    return dict(model=key, sites=identities, **decision(summaries))


def run(study):
    models, key = fit.load(study)
    code = digest(Path(__file__).read_bytes())
    folder = study / "views"
    for seed in TEST:
        report, times = trial(seed, models)
        raw = canonical(dict(model=key, code=code, **report))
        seal(folder / f"site-{seed}.json", raw)
        seal(
            folder / f"site-{seed}-time.json",
            canonical(dict(measurements=digest(raw), rows=times)),
        )
        print("terrain", seed, report["summary"]["methods"]["view"], flush=True)
    result = evidence(study, key)
    seal(folder / "decision.json", canonical(result))
    print(result, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    run(parser.parse_args().study)


if __name__ == "__main__":
    main()
