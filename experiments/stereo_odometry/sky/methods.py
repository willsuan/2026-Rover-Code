"""Generate sealed connectivity-limited direction estimates without a position reader."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
import numpy as np

from rover_replay.records import canonical, digest
from .. import attitude, aiding
from . import observations, estimator, sun

PREVIOUS = ("vision", "tilt", "anchored")
CANDIDATES = {
    "absolute": estimator.Options(fixed=True, bias_deg=0.0),
    "yaw": estimator.Options(bias_deg=0.0),
    "steady": estimator.Options(noise_deg=0.018, tilt_deg=0.8, bias_deg=0.0),
    "vector": estimator.Options(bias_deg=0.0, yaw_only=False),
    "yaw_bias": estimator.Options(),
    "vector_bias": estimator.Options(yaw_only=False),
}
ALL = (*PREVIOUS, *CANDIDATES)
FAULTS = ("clean", "occluded", "jumps", "bias", "no_sun", "no_vectors")


def present(session, fault):
    """Interventions alter direction readings, never camera or survey data."""
    if fault not in FAULTS:
        raise ValueError("unknown intervention")
    start = session.stamps[0]
    duration = session.stamps[-1] - start
    vertical = aiding.sensor_rotation([-0.015, -0.790, 0.612], -3.11).T @ np.array(
        [0.0, 0.0, 1.0]
    )
    seen = 0
    last = None
    counts = Counter()
    out = []
    for item in session.events:
        key = item.source
        if fault == "no_vectors":
            counts["omitted_" + key] += 1
            continue
        if key == "tilt":
            last = item
            out.append(item)
            continue
        when = 3 * (item.time_us - start)
        if fault == "no_sun" or (
            fault == "occluded" and duration <= when < 2 * duration
        ):
            counts["omitted_sun"] += 1
            continue
        if item.time_us >= start:
            seen += 1
        change = 0.0
        if fault == "jumps" and seen > 0 and seen % 7 == 0:
            change = 30.0
        if fault == "bias" and when >= duration:
            change = 3.0
        if change:
            if last and 0 <= item.time_us - last.time_us <= 500_000:
                axis = -np.asarray(last.camera_vector)
                counts["measured_vertical"] += 1
            else:
                axis = vertical
                counts["nominal_vertical"] += 1
            vector = attitude.exp(np.radians(change) * axis) @ item.camera_vector
            item = replace(item, camera_vector=tuple(map(float, vector)))
        out.append(item)
    return tuple(out), dict(counts)


def advance(session, method, events):
    if method == "vision":
        return dict(
            path=path(session.initial, session.turns),
            counts={},
            ages_us={},
            updates=None,
        )
    if method in PREVIOUS:
        observer = attitude.Attitude(
            session.stamps[0],
            session.initial,
            aiding.LATITUDE,
            sun_gain=0.075 if method == "anchored" else 0.0,
        )
    else:
        observer = estimator.Filter(
            session.stamps[0], session.initial, sun.DEVON, CANDIDATES[method]
        )
    turns = []
    updates = []
    for stamp, delta, samples in observations.intervals(session, events):
        modified = observer.step(stamp, delta, samples)
        if not np.array_equal(modified[:3, 3], delta[:3, 3]):
            raise ValueError("stereo translation changed")
        updates.append(
            float(np.linalg.norm(attitude.log(modified[:3, :3] @ delta[:3, :3].T)))
        )
        turns.append(modified)
    ages = observer.ages() if isinstance(observer, estimator.Filter) else {}
    return dict(
        path=path(session.initial, turns),
        counts=dict(observer.counts),
        ages_us=ages,
        updates=dict(maximum_rad=max(updates, default=0.0), total_rad=sum(updates)),
    )


def path(initial, transforms):
    p = np.eye(4)
    p[:3, :3] = initial
    rows = [p[:3, 3].tolist()]
    for transform in transforms:
        p = p @ transform
        rows.append(p[:3, 3].tolist())
    return rows


def run(session, fault, methods=ALL):
    readings, counts = present(session, fault)
    forecasts = {method: advance(session, method, readings) for method in methods}
    return dict(
        version="asynchronous-directions-1",
        section=session.section,
        reader=session.reader,
        camera=session.inputs,
        launch=session.initial.tolist(),
        available=session.span,
        intervals=session.intervals,
        stopped=session.break_reason,
        timestamps=digest(canonical(list(session.stamps))),
        perturbation=fault,
        edits=counts,
        events=digest(
            canonical(
                [
                    dict(
                        time_us=r.time_us, source=r.source, vector=list(r.camera_vector)
                    )
                    for r in readings
                ]
            )
        ),
        received=dict(Counter(r.source for r in readings)),
        forecasts=forecasts,
    )
