"""Check a strictly past-only surface against later distinctive stereo patches."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from stereo_odometry import motion
from stereo_odometry.window.source import resolve

from ... import cloud, collect, geometry, memory, quality
from ...completion import PRIMARY, compare as completion
from ...cpu import predict
from ...patches import inference, match
from .. import RETAIN, compare as disk, scan
from . import METHODS, compare, fit, projection

COUNT = 16
OFFSETS = (0, 30, 60, 89)
GROUPS = ("main", "strict")


def starts(route):
    if route.number != PRIMARY:
        raise ValueError("unexpected cart route")
    ids = []
    for a, b in completion.windows(route):
        if a + OFFSETS[-1] + COUNT > b:
            raise ValueError("short camera block")
        ids.extend(a + delta for delta in OFFSETS)
    return ids


def clips(stream, schedule):
    count = 0
    data = []
    for index, stamp, pair in stream:
        if count >= len(schedule):
            break
        requested = schedule[count] + len(data)
        if index < requested:
            continue
        if index != requested:
            raise ValueError("missing cart exposure")
        data.append((stamp, pair))
        if len(data) == COUNT + 1:
            yield schedule[count], data
            count += 1
            data = []
    if count != len(schedule):
        raise ValueError("incomplete cart study")


def forecast(pairs, left, models):
    """Only the sixteen measured pairs and the next left exposure enter the map."""
    import _surface_checks as native

    if len(pairs) != COUNT or any(p.camera != pairs[0].camera for p in pairs):
        raise ValueError("changed map input")
    camera = pairs[0].camera
    cv.setRNGSeed(collect.SEED)
    start = predict.timestamp()
    state = np.eye(4)
    history = None
    poses, points, depth, weight, gray = [], [], [], [], []
    for j, pair in enumerate(pairs):
        step = None if history is None else memory.predict(history, pair.left)
        if step is not None:
            state = state @ motion.invert(step.pose.current_from_previous)
        history = memory.update(pair, step)
        points.append(
            cloud.samples(camera, pair.left, history.measured, history.fused, state, j)
        )
        poses.append(motion.invert(state))
        depth.append(history.measured.d)
        weight.append(history.measured.weight)
        gray.append(pair.left)
    pose = geometry.locate(camera, pairs[-1].left, left, history.measured)
    right_from_map = (
        geometry.right_from_left(camera)
        @ pose.current_from_previous
        @ motion.invert(state)
    )
    if not any(len(group) for group in points):
        return None
    merged = cloud.merge(points)
    if not len(merged):
        return None
    features = native.evidence(
        merged,
        scan.transforms(poses),
        scan.calibration(camera),
        np.stack(depth),
        np.stack(weight),
        np.stack(gray),
    )
    surface = scan.Surface(merged, features, None)
    prepared = projection.prepare(surface, models)
    built = predict.timestamp()
    view = projection.predict_view(prepared, right_from_map, camera, models["view"])
    if view is None:
        return None
    timing = dict(
        reconstruction=predict.duration(start, built),
        total=predict.duration(start, predict.timestamp()),
        **view.elapsed,
    )
    return view, len(merged), pose.inliers, timing


def check(view, positions, observations):
    """Also compare rankings on exactly the same independently checked rays."""
    if not len(positions):
        return dict(count=0)
    d = view.mapped.disparity[view.mapped.support][positions]
    bad = ~quality.good(d, observations)

    def counts(mask):
        return dict(accepted=int(mask.sum()), wrong=int(np.sum(mask & bad)))

    fixed = {key: counts(mask[positions]) for key, mask in view.masks.items()}
    n = int(len(bad) * RETAIN)
    matched = {
        key: counts(disk.retained(values[positions], n))
        for key, values in view.scores.items()
    }
    return dict(count=len(d), fixed=fixed, matched=matched)


def attempt(start, frames, models):
    row = dict(first=start, target=start + COUNT)
    if np.any(np.diff([stamp for stamp, _ in frames]) > collect.GAP_US):
        return dict(**row, status="gap"), None
    pairs = [pair for _, pair in frames[:-1]]
    target = frames[-1][1]
    try:
        result = forecast(pairs, target.left, models)
    except motion.Lost as exc:
        return dict(**row, status="lost", reason=str(exc)), None
    if result is None:
        return dict(**row, status="empty"), None

    view, disks, inliers, times = result
    # Frozen masks on the complete image precede both new-image corner search
    # and the matched ranking diagnostic restricted to accepted patch labels.
    labels = match.reciprocal(target)
    hits = np.flatnonzero(view.mapped.support)
    i, j = inference.intersect(hits, labels)
    k = labels.strict[j]
    row.update(
        status="ok",
        disks=disks,
        inliers=inliers,
        pixels=target.left.size,
        hits=len(hits),
        corners=labels.corners,
        labels=len(labels.indices),
        strong=int(labels.strict.sum()),
        dense={name: int(mask.sum()) for name, mask in view.masks.items()},
        main=check(view, i, labels.disparity[j]),
        strict=check(view, i[k], labels.disparity[j[k]]),
    )
    return row, dict(first=start, **times)


def subset(rows):
    valid = [row for row in rows if row["count"]]
    count = sum(r["count"] for r in valid)
    results = dict(count=count, empty=len(rows) - len(valid))
    for criterion in ("fixed", "matched"):
        outcomes = {}
        for method in valid[0][criterion] if valid else []:
            n = sum(row[criterion][method]["accepted"] for row in valid)
            wrong = sum(row[criterion][method]["wrong"] for row in valid)
            outcomes[method] = dict(
                coverage=disk.ratio(n, count),
                bad=disk.ratio(wrong, n),
                accepted=n,
                wrong=wrong,
            )
        results[criterion] = outcomes
    return results


def decision(items):
    if any(
        not group["count"]
        or not group["matched"]["view"]["accepted"]
        or not group["fixed"]["view"]["accepted"]
        or not group["fixed"]["prior"]["accepted"]
        for group in items.values()
    ):
        return dict(promising=False, reason="insufficient overlap")
    matched = all(
        group["matched"]["view"]["bad"] < group["matched"][method]["bad"]
        for group in items.values()
        for method in METHODS[:-1]
    )
    fixed = all(
        group["fixed"]["view"]["bad"] <= group["fixed"]["prior"]["bad"]
        and group["fixed"]["view"]["coverage"] >= group["fixed"]["prior"]["coverage"]
        for group in items.values()
    )
    return dict(matched=matched, fixed=fixed, promising=matched and fixed)


def summarize(rows):
    valid = [row for row in rows if row["status"] == "ok"]
    keys = ("pixels", "hits", "corners", "labels", "strong")
    sizes = {key: sum(r[key] for r in valid) for key in keys}
    totals = {
        key: sum(row["dense"][key] for row in valid)
        for key in (valid[0]["dense"] if valid else {})
    }
    groups = {name: subset([row[name] for row in valid]) for name in GROUPS}
    return dict(
        statuses=dict(Counter(row["status"] for row in rows)),
        reasons=dict(Counter(row["reason"] for row in rows if row["status"] == "lost")),
        **sizes,
        dense=totals,
        groups=groups,
        decision=decision(groups),
    )


def run(root, study):
    models, key = fit.load(study)
    folder = study / "views"
    evidence = (folder / "decision.json").read_bytes()
    if parse(evidence) != compare.evidence(study, key):
        raise ValueError("different held comparisons")
    route = resolve(PRIMARY)
    rows, timings = [], []
    for start, frames in clips(route.frames(root), starts(route)):
        row, timing = attempt(start, frames, models)
        rows.append(row)
        if timing:
            timings.append(timing)
        print("clip", len(rows), row["status"], flush=True)
    summary = summarize(rows)
    raw = canonical(
        dict(
            model=key,
            held=digest(evidence),
            section=PRIMARY,
            archive=route.archive,
            sources={
                Path(module).stem: digest(Path(module).read_bytes())
                for module in (
                    __file__,
                    match.__file__,
                    inference.__file__,
                    completion.__file__,
                )
            },
            rows=rows,
            summary=summary,
        )
    )
    seal(folder / "cart.json", raw)
    seal(
        folder / "cart-time.json",
        canonical(dict(measurements=digest(raw), rows=timings)),
    )
    print(summary, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    run(args.root, args.study)


if __name__ == "__main__":
    main()
