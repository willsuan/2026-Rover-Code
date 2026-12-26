"""Retrospective reciprocal patch checks on the earlier section 08 blocks."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import cv2 as cv
import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from stereo_odometry import motion
from stereo_odometry.window.source import resolve

from .. import collect, memory, quality
from ..completion import PRIMARY, compare as prior, fit as prior_fit
from ..cpu import predict
from . import METHODS, RANKINGS, SUBSETS, fit, inference, match


def mean(values):
    return float(np.mean(values, dtype=float))


def score(output, i, reference):
    """Compare methods at exactly the same sparse locations."""
    if not len(i):
        return dict(count=0)
    comparison = {}
    for name in METHODS:
        d = output.disparities[name][i]
        error = np.abs(d - reference)
        comparison[name] = dict(
            mae=mean(error),
            above_one=mean(error > 1),
            axial=mean(error > 0.1 * d),
        )
    good = quality.good(output.disparities["fused"][i], reference)
    retained = max(1, int(0.7 * len(i)))
    ranked, calibration = {}, {}
    for key in RANKINGS:
        value = output.ranking[key][i]
        keep = np.argsort(-value, kind="stable")[:retained]
        ranked[key] = mean(~good[keep])
        if key in ("patch", "procedural"):
            gate = value >= 0.95
            calibration[key] = dict(
                brier=mean((good - value) ** 2),
                coverage=mean(gate),
                accepted=int(gate.sum()),
                wrong=int((gate & ~good).sum()),
                failure=mean(~good[gate]) if gate.any() else None,
            )
    return dict(
        count=len(i),
        retained=retained,
        bad=mean(~good),
        comparison=comparison,
        ranked=ranked,
        calibration=calibration,
    )


def summarize_subset(rows, group):
    valid = [row for row in rows if row[group]["count"]]
    if not valid:
        raise ValueError("no sparse labels")
    records = [row[group] for row in valid]
    estimates = {
        name: {
            metric: mean([record["comparison"][name][metric] for record in records])
            for metric in ("mae", "above_one", "axial")
        }
        for name in METHODS
    }
    ranking = {
        name: mean([record["ranked"][name] for record in records]) for name in RANKINGS
    }
    calibration = {}
    for name in ("patch", "procedural"):
        data = [record["calibration"][name] for record in records]
        nonempty = [r["failure"] for r in data if r["failure"] is not None]
        calibration[name] = dict(
            brier=mean([r["brier"] for r in data]),
            coverage=mean([r["coverage"] for r in data]),
            accepted=sum(r["accepted"] for r in data),
            wrong=sum(r["wrong"] for r in data),
            failure=mean(nonempty) if nonempty else None,
            empty=len(data) - len(nonempty),
        )

    blocks = sorted({r["block"] for r in valid})
    gains = {}
    for method in METHODS[:-1]:
        diff = np.array(
            [
                r["comparison"][method]["mae"] - r["comparison"]["patch"]["mae"]
                for r in records
            ]
        )
        by_block = np.array(
            [mean(diff[[r["block"] == block for r in valid]]) for block in blocks]
        )
        gains[method] = dict(
            block_wins=int((by_block > 0).sum()),
            losses=int((diff < 0).sum()),
            worst=float(diff.min()),
            worst_index=valid[int(diff.argmin())]["index"],
        )
    return dict(
        samples=sum(r["count"] for r in records),
        retained=sum(r["retained"] for r in records),
        frames=len(valid),
        empty=len(rows) - len(valid),
        blocks=len(blocks),
        comparison=estimates,
        gains=gains,
        bad=mean([r["bad"] for r in records]),
        ranked=ranking,
        calibration=calibration,
    )


def decision(data):
    better = all(
        result["comparison"]["patch"]["mae"] < result["comparison"][method]["mae"]
        for result in data.values()
        for method in METHODS[:-1]
    )
    blocks = data["main"]["blocks"] == 11 and all(
        item["block_wins"] > 5 for item in data["main"]["gains"].values()
    )
    outliers = all(
        result["comparison"]["patch"]["above_one"]
        <= result["comparison"][method]["above_one"]
        for result in data.values()
        for method in ("single", "fused")
    )
    ranking = all(
        result["ranked"]["patch"] < result["ranked"][method]
        for result in data.values()
        for method in RANKINGS[:-1]
    )
    return dict(
        lower_mae=better,
        block_majority=blocks,
        no_more_outliers=outliers,
        prefer_correction=better and blocks and outliers,
        prefer_ranking=ranking,
    )


def summarize(rows):
    accepted = [row for row in rows if row["status"] == "ok"]
    subsets = {group: summarize_subset(accepted, group) for group in SUBSETS}
    return dict(
        accepted=len(accepted),
        gaps=sum(row["status"] == "gap" for row in rows),
        refused=sum(row["status"] == "lost" for row in rows),
        corners=sum(r["corners"] for r in accepted),
        labels=sum(r["labels"] for r in accepted),
        strong=sum(r["strong"] for r in accepted),
        common=sum(r["common"] for r in accepted),
        subsets=subsets,
        decision=decision(subsets),
    )


def replay(frames, expected, engine, models):
    cv.setRNGSeed(collect.SEED)
    allowed = {r["index"] for r in expected}
    history, previous = None, 0
    rows, timings = [], []
    for index, stamp, pair in frames:
        if index not in allowed:
            history = None
            continue
        saved = expected[len(rows)]
        if index != saved["index"] or stamp != saved["stamp_us"]:
            raise ValueError("changed frame identity")
        row = dict(index=index, stamp_us=stamp, block=saved["block"])
        step = None
        if history is None or stamp - previous > collect.GAP_US:
            row["status"] = "start" if history is None else "gap"
        else:
            try:
                output = inference.forecast(engine, models, history, pair.left)
            except motion.Lost as exc:
                row.update(status="lost", reason=str(exc))
            else:
                # All control and learned predictions exist on the entire common mask.
                frame = output.frame
                step = frame.step
                if (
                    saved["status"] != "ok"
                    or step.pose.inliers != saved["inliers"]
                    or mean(frame.scale > 0) != saved["coverage"]
                    or abs(
                        mean(np.abs(frame.image - pair.right)) - saved["all"]["carry"]
                    )
                    > 1e-8
                ):
                    raise ValueError("changed base projection")
                start = predict.timestamp()
                labels = match.reciprocal(pair)
                i, j = inference.intersect(output.indices, labels)
                strong = labels.strict[j]
                timings.append(
                    dict(
                        index=index,
                        **output.elapsed,
                        labels=predict.duration(start, predict.timestamp()),
                    )
                )
                row.update(
                    status="ok",
                    common=len(output.indices),
                    corners=labels.corners,
                    labels=len(labels.indices),
                    strong=int(labels.strict.sum()),
                    main=score(output, i, labels.disparity[j]),
                    strict=score(output, i[strong], labels.disparity[j[strong]]),
                )
        if row["status"] != saved["status"] or row.get("reason") != saved.get("reason"):
            raise ValueError("changed tracking decision")
        rows.append(row)
        history = memory.update(pair, step)
        previous = stamp
        if len(rows) % 200 == 0:
            print("checked", len(rows), flush=True)

    if len(rows) != len(expected):
        raise ValueError("incomplete patch replay")
    return rows, timings


def cost(timings):
    return {
        key: {
            clock: np.percentile([r[key][clock] for r in timings], [50, 95]).tolist()
            for clock in ("cpu_ms", "wall_ms")
        }
        for key in ("base", "common", "learned", "labels")
    }


def run(root, study, accelerate):
    engine, models, source, key = fit.load(study, accelerate)
    folder = study / "patches"
    raw = (study / "completion" / f"section{PRIMARY}.json").read_bytes()
    earlier = parse(raw)
    route = resolve(PRIMARY)
    _, previous = prior_fit.load(study / "completion", source["parent"])
    expected = [
        (i, group)
        for group, (a, b) in enumerate(prior.windows(route))
        for i in range(a, b + 1)
    ]
    if (
        earlier["section"] != route.number
        or earlier["archive"] != route.archive
        or earlier["model"] != previous
        or earlier["parent"] != source["parent"]
        or earlier.get("module") != source.get("module")
        or earlier["accelerated"] != accelerate
        or earlier["opencv"] != source["opencv"]
        or earlier["code"]["compare.py"] != digest(Path(prior.__file__).read_bytes())
        or earlier["summary"] != prior.summarize(earlier["rows"])
        or [(r["index"], r["block"]) for r in earlier["rows"]] != expected
    ):
        raise ValueError("different section 08 evidence")
    rows, timings = replay(route.frames(root), earlier["rows"], engine, models)
    summary = summarize(rows)
    raw = canonical(
        dict(
            section=PRIMARY,
            earlier=digest(raw),
            model=key,
            source=digest(Path(__file__).read_bytes()),
            rows=rows,
            summary=summary,
        )
    )
    seal(folder / "measurements.json", raw)
    seal(
        folder / "timings.json",
        canonical(dict(measurements=digest(raw), rows=timings, summary=cost(timings))),
    )
    print(summary)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument("--accelerate", action="store_true")
    args = parser.parse_args()
    run(args.root, args.study, args.accelerate)


if __name__ == "__main__":
    main()
