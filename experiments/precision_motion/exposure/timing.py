"""Re-render held drives and time each reader independently, in opposite orders."""

from __future__ import annotations

import argparse
from pathlib import Path
import platform
from time import perf_counter_ns

import cv2
import numpy as np

from keyframe_motion import cohort, edges, online as keyframe, profile as key_profile
from rover_replay.records import digest
from study_io import opencv
from .. import online, profile, radius
from . import optics, replay, scenes, score, tracker


class _Independent:
    """No other method provides this reader's visual observations or pose."""

    def __init__(self, name, release, key_model, up, first, multiplier):
        if name not in replay.METHODS:
            raise ValueError("unknown exposure reader")
        self.name = name
        if name == "adaptive":
            self.tracker = tracker.Tracker(release, up, first, multiplier=multiplier)
            return
        if name in ("keyframe", "sticky"):
            self.key = keyframe.Filter(key_model, first is not None)
        if name == "keyframe":
            self.front = edges.Frontend(up, first)
            return
        if name == "always":
            first = optics.normalize(first, weighted=False)
        if name == "uniform":
            first = optics.uniform(0, first)
        if name == "sticky":
            self.switched = optics.inspect(0, first).suspect
        if name == "stacked":
            self.meter = radius.Stream(release.diagnostic, release.recurrent)
        self.raw = online.Tracker(release.reader, up, first)

    def update(self, i, requests, rates, pair):
        if self.name == "adaptive":
            out = self.tracker.update(i, requests, rates, pair)
            return out.pose, out.radius_m
        if self.name == "keyframe":
            obs = self.front.update(i, requests, rates, pair)
            return self.key.advance(obs).pose, None
        if self.name == "always":
            pair = optics.normalize(pair, weighted=False)
        if self.name == "uniform":
            pair = optics.uniform(i, pair)
        out, obs, z = self.raw.update(i, requests, rates, pair)
        if self.name == "stacked":
            return out.pose, self.meter.update(out, obs, z)
        if self.name == "sticky":
            self.switched |= optics.inspect(i, pair).suspect
            old = self.key.advance(obs)
            return (old.pose if self.switched else out.pose), None
        return out.pose, None


def measure(method, data, release, key_model, multiplier):
    start = perf_counter_ns()
    stream = _Independent(
        method, release, key_model, data.up, data.frames[0], multiplier
    )
    initial = perf_counter_ns() - start
    times, poses, scales = [initial], [], []
    for block in data.blocks():
        start = perf_counter_ns()
        pose, r = stream.update(*block)
        times.append(perf_counter_ns() - start)
        poses.append(pose)
        if r is not None:
            scales.append(r)
    return np.stack(poses), np.asarray(scales), times


def check(expected, got):
    if expected.shape != got.shape or not np.isfinite(got).all():
        raise ValueError("incomplete timed replay")
    deviation = float(np.max(abs(expected - got)))
    if deviation > 1e-9:
        raise ValueError("timed replay disagreement")
    return deviation


def order(index, reverse):
    methods = replay.METHODS
    k = index % len(methods)
    seq = methods[k:] + methods[:k]
    return seq[::-1] if reverse else seq


def durations(ns):
    ms = np.asarray(ns) * 1e-6
    if not ms.size or not np.isfinite(ms).all() or ms.min() <= 0:
        raise ValueError("invalid exposure timing")
    return dict(
        n=ms.size,
        median_ms=float(np.median(ms)),
        p95_ms=float(np.quantile(ms, 0.95)),
        p99_ms=float(np.quantile(ms, 0.99)),
        max_ms=float(ms.max()),
    )


def summarize(samples):
    summary = {}
    for method in replay.METHODS:
        a = np.asarray([s[method] for s in samples])
        if a.shape != (len(samples), scenes.STEPS + 1):
            raise ValueError("incomplete timed history")
        summary[method] = dict(
            replay=durations(a.sum(-1)),
            initial=durations(a[:, 0]),
            between=durations(a[:, 1::2]),
            camera=durations(a[:, 2::2]),
            updates=durations(a[:, 1:]),
        )
    return summary


def run(root: Path, out: Path, *, progress=None):
    opencv.serial()
    cv2.setRNGSeed(30)
    comparison = score.run(root, verify=True)
    release = profile.load()
    model = key_profile.load().reader
    cal = score.calibrate(score.read(root, "cal"))
    calibration = cohort.store(root / "calibration.json", cal, True)
    multiplier = cal["multiplier"]
    passes = ([], [])
    checks = []
    keys = {}
    for part in scenes.TEST:
        collection, items = replay.store(root, part)
        keys[part] = collection.inventory()[1]
        for row, x in collection.read():
            i = row["index"]
            if i % scenes.TAKE >= 2:
                continue
            info, clean, truth = scenes.acquire(items[i])
            if any(row[k] != v for k, v in info.items()) or not np.array_equal(
                x["truth"], truth
            ):
                raise ValueError("different motion for timing")
            for j, view in enumerate(scenes.VIEWS):
                data = scenes.intervene(clean, view, row["seed"], row["draw"])
                if scenes.stamp(data.frames) != row["views"][view]:
                    raise ValueError("different images for timing")
                if not checks:
                    for name in replay.METHODS:
                        measure(name, data, release, model, multiplier)

                worst = 0.0
                for rep, samples in enumerate(passes):
                    times = {}
                    for name in order(len(checks), rep):
                        poses, bounds, times[name] = measure(
                            name, data, release, model, multiplier
                        )
                        expected = x["poses"][j, replay.METHODS.index(name)]
                        worst = max(worst, check(expected, poses))
                        if name in replay.UNCERTAINTY:
                            expected = x["scale"][j, replay.UNCERTAINTY.index(name)]
                            if name == "adaptive":
                                expected = expected * multiplier
                            worst = max(worst, check(expected, bounds))
                    samples.append(times)
                if scenes.stamp(data.frames) != row["views"][view]:
                    raise ValueError("timing modified the source")
                checks.append(
                    dict(
                        part=part,
                        index=i,
                        view=view,
                        group=row["group"],
                        worst_abs=worst,
                    )
                )
            if progress:
                progress(len(checks))
    if len(checks) != 2 * len(scenes.TEST) * len(scenes.GROUPS) * len(scenes.VIEWS):
        raise ValueError("incomplete timing sample")
    result = dict(
        format="exposure-timing-1",
        scope="synthetic",
        comparison=comparison,
        source=keys,
        calibration=calibration,
        parallel=opencv.verify(),
        machine=platform.machine(),
        python=platform.python_version(),
        driver=digest(Path(__file__).read_bytes()),
        checks=checks,
        methods=replay.METHODS,
        ns=passes,
        summary=[summarize(samples) for samples in passes],
    )
    return cohort.store(out, result, False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    print(run(a.root, a.out, progress=lambda n: print(n, flush=True)))


if __name__ == "__main__":
    main()
