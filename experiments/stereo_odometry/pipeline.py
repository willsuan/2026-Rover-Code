"""Camera-only adjacent intervals. All gaps and failed estimates stay in the stream."""

from __future__ import annotations
from dataclasses import replace
import time

import cv2 as cv

from .motion import Lost, solve
from .sparse import match


def evaluate(cam, data, methods):
    results = {}
    for name in methods:
        solver = name
        tracks = data
        if name == "bias_test":
            tracks = replace(data, next_disparity=data.next_disparity + 0.25)
            solver = "stereo"
        start = time.perf_counter_ns()
        try:
            est = solve(cam, tracks, solver)
            row = dict(
                accepted=True,
                transform=est.previous_from_current.tolist(),
                inliers=est.inliers,
                stereo_inliers=est.stereo_inliers,
                cells=est.cells,
                median_px=est.median_px,
                p95_px=est.p95_px,
            )
        except Lost as exc:
            row = dict(accepted=False, reason=str(exc))
        row["solve_ns"] = time.perf_counter_ns() - start
        results[name] = row
    return results


def estimate(stream, *, methods=("pnp", "stereo"), matcher=match, budget=600):
    cv.setNumThreads(1)
    cv.setRNGSeed(86)
    previous = None
    last_index = last_time = -1
    rows = []
    for index, stamp, frame in stream:
        if previous is not None:
            if index <= last_index or stamp <= last_time:
                raise ValueError("unordered_stream")
            if previous.camera != frame.camera:
                raise ValueError("camera_changed")
            if index != last_index + 1 or stamp - last_time > 3000000:
                answers = {
                    key: dict(accepted=False, reason="capture_gap", solve_ns=0)
                    for key in methods
                }
                measured = candidates = 0
            else:
                start = time.perf_counter_ns()
                data = matcher(previous, frame, budget=budget)
                measured = time.perf_counter_ns() - start
                candidates = len(data)
                answers = evaluate(frame.camera, data, methods)
            rows.append(
                dict(
                    first=last_index,
                    second=index,
                    delta_us=stamp - last_time,
                    tracks=candidates,
                    matching_ns=measured,
                    methods=answers,
                )
            )
        previous, last_index, last_time = frame, index, stamp
    if not rows:
        raise ValueError("empty_sequence")
    return rows
