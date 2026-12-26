"""Match six estimators to the same seven optical histories and archive their paths."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from keyframe_motion import cohort, online as keyframe, profile as key_profile
from rover_replay.records import canonical, digest
from study_io import blocks, opencv
from visual_motion import archive
from visual_motion.reacquire import accelerated

from .. import capture, glare, online, profile, radius
from . import scenes, optics, tracker

METHODS = ("stacked", "keyframe", "sticky", "always", "uniform", "adaptive")
UNCERTAINTY = ("stacked", "adaptive")
REASONS = ("between", "missing", "unsupported", "ignored", "updated", "unusable")


def compare(data, release, key_model):
    """Reuse the unchanged broad search for the two raw methods and their switch."""
    first = data.frames[0]
    raw = online.Tracker(release.reader, data.up, first)
    meter = radius.Stream(release.diagnostic, release.recurrent)
    old = keyframe.Filter(key_model, first is not None)
    fallback = optics.inspect(0, first).suspect
    always = online.Tracker(
        release.reader, data.up, optics.normalize(first, weighted=False)
    )
    uniform = online.Tracker(release.reader, data.up, optics.uniform(0, first))
    candidate = tracker.Tracker(release, data.up, first)

    poses, scales, reasons = [], [], []
    closure = []
    evidence = [candidate.initial]
    for i, requests, rates, pair in data.blocks():
        r, obs, z = raw.update(i, requests, rates, pair)
        k = old.advance(obs)
        fallback |= optics.inspect(i, pair).suspect
        a, _, _ = always.update(
            i, requests, rates, optics.normalize(pair, weighted=False)
        )
        u, _, _ = uniform.update(i, requests, rates, optics.uniform(i, pair))
        t = candidate.update(i, requests, rates, pair)
        poses.append(
            [r.pose, k.pose, k.pose if fallback else r.pose, a.pose, u.pose, t.pose]
        )
        scales.append([meter.update(r, obs, z), t.scale_m])
        evidence.append(t.evidence)
        closure.append(-1.0 if t.closure_m is None else t.closure_m)
        reasons.append([REASONS.index(x) for x in (r.reason, t.reason)])
    return dict(
        poses=np.stack(poses, axis=1),
        scale=np.asarray(scales).T,
        reason=np.asarray(reasons, dtype="i1").T,
        state=np.array([e.state for e in evidence], dtype="i1"),
        quality=np.array([[e.clipped, e.extreme] for e in evidence]),
        closure_m=np.array(closure),
    )


def record(item, release, key_model):
    row, data, truth = scenes.acquire(item)
    source = scenes.stamp(data.frames)
    stamps = {}
    runs = []
    for view in scenes.VIEWS:
        x = scenes.intervene(data, view, row["seed"], row["draw"])
        stamps[view] = scenes.stamp(x.frames)
        runs.append(compare(x, release, key_model))
        if scenes.stamp(x.frames) != stamps[view]:
            raise ValueError("modified replay input")
    if scenes.stamp(data.frames) != source or len(
        {s["digest"] for s in stamps.values()}
    ) != len(scenes.VIEWS):
        raise ValueError("unexpected camera intervention")
    arrays = {k: np.stack([r[k] for r in runs]) for k in runs[0]}
    return dict(row, views=stamps), dict(arrays, truth=truth.astype(float))


def validate(x, n):
    v, t = len(scenes.VIEWS), scenes.STEPS
    expected = {
        "truth": (t, 3),
        "poses": (v, len(METHODS), t, 3),
        "scale": (v, 2, t),
        "reason": (v, 2, t),
        "state": (v, t + 1),
        "quality": (v, t + 1, 2),
        "closure_m": (v, t),
    }
    if set(x) != set(expected):
        raise ValueError("incomplete exposure record")
    for k, dims in expected.items():
        kind = np.int8 if k in ("state", "reason") else np.float64
        if (
            x[k].shape != (n, *dims)
            or x[k].dtype != kind
            or not np.isfinite(x[k]).all()
        ):
            raise ValueError("bad exposure record " + k)
    state = x["state"]
    reason = x["reason"]
    closure = x["closure_m"]
    if (
        x["scale"].min() <= 0
        or np.any((closure < 0) & (closure != -1))
        or np.any((closure >= 0) & (state[..., 1:] < optics.State.NOMINAL))
        or np.any(closure[..., :9] != -1)
        or x["quality"].min() < 0
        or x["quality"].max() > 1
        or state.min() < 0
        or state.max() >= len(optics.State)
        or reason.min() < 0
        or reason.max() >= len(REASONS)
        or state[..., 1::2].any()
        or (state[..., ::2] == 0).any()
        or reason[..., ::2].any()
        or (reason[..., 1::2] == 0).any()
        or np.any(
            (state[..., 1:] == optics.State.UNUSABLE)
            != (reason[:, :, 1] == REASONS.index("unusable"))
        )
        or np.any(
            (state[..., 1:] == optics.State.ABSENT)
            != (reason[:, :, 1] == REASONS.index("missing"))
        )
    ):
        raise ValueError("inconsistent optical availability")
    missing = state[:, scenes.VIEWS.index("gap")] == optics.State.ABSENT
    blank = state[:, scenes.VIEWS.index("blank")] == optics.State.UNUSABLE
    poses = x["poses"]
    switched = np.maximum.accumulate(
        (state == optics.State.UNUSABLE) | (state == optics.State.DEGRADED),
        axis=-1,
    )[..., 1:]
    expected = np.where(
        switched[..., None],
        poses[:, :, METHODS.index("keyframe")],
        poses[:, :, METHODS.index("stacked")],
    )
    if not np.array_equal(expected, poses[:, :, METHODS.index("sticky")]):
        raise ValueError("noncausal or inconsistent fallback")
    if (
        not np.all(missing.sum(-1) == 4)
        or int((state == optics.State.ABSENT).sum()) != 4 * n
        or np.any(missing & ~blank)
        or not np.array_equal(poses[:, -2, -2:], poses[:, -1, -2:])
        or not np.array_equal(x["scale"][:, -2, -1], x["scale"][:, -1, -1])
    ):
        raise ValueError("mismatched blank and gap probes")


def store(root: Path, part: str):
    import _ground_alignment

    source, items = scenes.plan(root / "pool", part)
    cfg = archive.spec("test", len(items), 2, scenes.SEEDS[part][0])
    cfg.pop("solvers")
    cfg.update(
        format="precision-exposure-1",
        part=part,
        methods=METHODS,
        uncertainty=UNCERTAINTY,
        views=scenes.VIEWS,
        seeds=scenes.SEEDS[part],
        source=source,
        examples=digest(canonical([asdict(x) for x in items])),
        parallel=opencv.verify(),
        driver=digest(Path(__file__).read_bytes()),
        native=digest(Path(_ground_alignment.__file__).read_bytes()),
        modules=capture.modules()
        | cohort.software(
            accelerated,
            online,
            keyframe,
            profile,
            radius,
            glare,
            scenes,
            tracker,
            optics,
        ),
        pose=profile.POSE,
        scale=profile.SCALE,
        calibration=profile.CALIBRATION,
        keyframe=key_profile.PROFILE,
    )
    return blocks.Archive(root / "paths" / part, cfg, validate), items


def publish(root, part, *, verify=False, progress=None):
    opencv.serial()
    cv2.setRNGSeed(30)
    release = profile.load()
    model = key_profile.load().reader
    collection, items = store(root, part)

    def collect(index):
        row, x = record(items[index], release, model)
        return dict(row, index=index), x

    return collection.publish(collect, verify=verify, progress=progress)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("parts", nargs="+", choices=tuple(scenes.SEEDS))
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    for part in a.parts:

        def progress(n, t):
            print(part, n, round(t, 1), flush=True)

        print(
            part, publish(a.root, part, verify=a.verify, progress=progress), flush=True
        )


if __name__ == "__main__":
    main()
