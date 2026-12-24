"""Compare camera reacquisition estimates on one finished, synchronized recording."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import math
from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np

from rover_replay.geometry import Pose
from rover_replay.records import canonical, digest, parse
from visual_motion.reacquire import bundle, compete, observer, wide
import rate_review as drive
import visual_review as V


def anchor_frame(timeline, pair):
    if pair is None:
        return None
    item = timeline[pair["sample"]]
    return dict(
        pair,
        **{k: item[k] for k in ("left_ns", "right_ns", "clock_bound_ns", "ready_ns")},
    )


def review(root, *, legacy=False):
    rec = V.open_recording(root)
    if not V.compatible(rec.mount, V.P.load()[1]):
        raise ValueError("requires nominal recovery camera and measured mount")
    reader = bundle.load()
    timeline = {x["sample"]: x for x in rec.spec["observations"]}
    slots = rec.body["pairs"]
    frames = rec.frames()
    first = next(frames)
    tracker = observer.Tracker(rec.up, first, reader.method, reader)
    requests = rec.requests()
    blocks = []
    offsets = {
        name: np.zeros(2) for name in (("wide",) if legacy else ("wide", "retained"))
    }
    events = []
    anchor = 0 if first is not None else None
    last_good = Pose(0.0, 0.0, 0.0)
    for index, frame in enumerate(frames, 1):
        begin = V.R.BLOCK * (index - 1)
        end = begin + V.R.BLOCK
        update = tracker.update(
            index, requests[begin:end], rec.gyro[begin : end + 1], frame
        )
        raw = update.prior.motion.pose
        event = None
        if update.adjustment is not None:
            if anchor is None or index - anchor < 2 or frame is None:
                raise ValueError("inconsistent recovery event")
            info = update.adjustment
            dx, dy = info.correction
            extra = dict(reason="unavailable", proposal=None)
            decision = wide.Check(None, "unavailable")
            if update.exposure is not None:
                e = update.exposure
                if e.blocks != index - anchor:
                    raise ValueError("unmatched gap boundaries")
                large = wide.proposal(e)
                result = wide.confirm(e, large)
                if not legacy:
                    decision = compete.decide(e, result)
                if result.delta is not None:
                    dx, dy = map(float, result.delta)
                extra = dict(
                    reason=result.reason,
                    proposal=large.delta.tolist(),
                    peak=large.score,
                    margin=large.margin,
                    disagreement_m=large.disagreement,
                    edge=large.edge,
                    prior_m=e.prior.tolist(),
                )
            event = dict(
                anchor=anchor,
                returned=index,
                skipped=index - anchor - 1,
                before=anchor_frame(timeline, slots[anchor]),
                after=anchor_frame(timeline, slots[index]),
                selected=asdict(info),
                wide=dict(extra, correction_m=[dx, dy]),
            )
            if not legacy:
                change = info.correction if decision.delta is None else decision.delta
                event["retained"] = dict(
                    reason=decision.reason, correction_m=list(map(float, change))
                )
            # Each alternative is a complete trajectory. A rejected candidate uses
            # the selected correction here and preserves its own history.
            c, s = math.cos(last_good.yaw), math.sin(last_good.yaw)
            for name, offset in offsets.items():
                dx, dy = event[name]["correction_m"]
                offset += np.array([c * dx - s * dy, s * dx + c * dy])
            events.append(event)
        if frame is not None:
            last_good = raw
            anchor = index
        methods = {"prior": raw, "selected": update.pose}
        for name, offset in offsets.items():
            methods[name] = Pose(
                float(raw.x + offset[0]), float(raw.y + offset[1]), raw.yaw
            )
        blocks.append(
            dict(
                index=index,
                taken_ms=rec.rows[V.R.ZERO + end].taken.ms,
                pair=slots[index],
                event=len(events) - 1 if event else None,
                velocity_mps=list(update.prior.motion.velocity),
                yaw_radps=update.prior.motion.yaw_rate,
                optical=list(update.prior.motion.available),
                missing=update.prior.motion.missing,
                observer={k: dict(pose=asdict(p)) for k, p in methods.items()},
            )
        )
    if len(blocks) != len(slots) - 1 or not blocks:
        raise ValueError("incomplete recovery frames")
    return dict(
        format="gap-review-1" if legacy else "gap-review-2",
        scope="passive-diagnostic",
        origin=rec.origin,
        launch=asdict(rec.launch),
        key=rec.launch.key,
        imu=rec.body["source"],
        camera=rec.spec["serial"],
        observed_wheels=rec.launch.layout,
        estimator_wheels="none",
        camera_profile=V.P.PROFILE,
        recovery_profile=bundle.PROFILE,
        selection=reader.key,
        method=reader.method,
        input_sha256=digest(rec.blob),
        rates_sha256=digest(rec.rates),
        camera_sha256=rec.body["camera_sha256"],
        first_direction_conflict_ms=rec.rate_report["first_direction_conflict_ms"],
        gyro_bias_radps=rec.bias.tolist(),
        intervals=len(blocks),
        lost=[i for i, x in enumerate(slots) if x is None],
        missing=sum(x["missing"] for x in blocks),
        events=events,
        blocks=blocks,
    )


def score(root, raw, reference, *, legacy=False):
    actual = review(root, legacy=legacy)
    if canonical(actual) + b"\n" != raw:
        raise ValueError("changed gap review")
    ref = drive.read(reference)
    result = V.compare(actual, raw, ref, "gap-score-1" if legacy else "gap-score-2")
    readings = parse(ref)["readings"]
    events = []
    for item in actual["events"]:
        n = item["returned"]
        truth = readings[n - 1]
        methods = {}
        for method, entry in actual["blocks"][n - 1]["observer"].items():
            pose = entry["pose"]
            methods[method] = math.hypot(
                pose["x"] - truth["x_m"], pose["y"] - truth["y_m"]
            )
        events.append(dict(returned=n, position_error_m=methods))
    return dict(result, events=events)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument("review", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--score", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument(
        "--v1", action="store_true", help="reproduce a three-way review or score"
    )
    a = p.parse_args()
    if bool(a.reference) != bool(a.score):
        p.error("provide both --reference and --score to use independent poses")
    try:
        if a.reference:
            payload = score(a.recording, drive.read(a.review), a.reference, legacy=a.v1)
            out = a.score
        else:
            payload = review(a.recording, legacy=a.v1)
            out = a.review
        print(
            drive.save(out, payload, a.verify),
            payload["origin"],
            payload["intervals"],
            len(payload["events"]),
        )
    except (
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        OSError,
        RecursionError,
        BadZipFile,
        cv2.error,
    ) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
