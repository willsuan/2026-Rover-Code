"""A fault generator and a delivery scheduler outside the frozen observers."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass, replace
from math import pi, sin

import numpy as np

from rover_replay.records import canonical, digest
from .. import aiding, attitude
from ..sky import estimator, methods, sun, study as original

READERS = ("vision", "anchored", "steady")
EXTRA = ("transport", "mount", "combined")
SCENARIOS = (*methods.FAULTS, *EXTRA)


def offset_mount():
    up = aiding.sensor_rotation([-0.015, -0.790, 0.612], -3.11).T @ np.array(
        [0.0, 0.0, 1.0]
    )
    return attitude.exp(np.deg2rad(1.2 * up + [0.0, 0.0, 0.6]))


def latency(seconds):
    delay = 80_000 + round(35_000 * sin(2 * pi * seconds / 7))
    return delay + (300_000 if 11 <= seconds % 23 < 12 else 0)


@dataclass(frozen=True)
class Delivered:
    batches: tuple
    edits: dict

    def counts(self):
        return dict(Counter(e.source for packet in self.batches for e in packet))

    def identity(self):
        return digest(
            canonical(
                [
                    [(e.source, e.time_us, e.camera_vector) for e in packet]
                    for packet in self.batches
                ]
            )
        )


def schedule(session, scenario):
    if scenario not in (*EXTRA, "clean"):
        raise ValueError("unknown schedule")
    anchor = session.stamps[0]
    packets = [[] for _ in session.turns]
    latest = {"sun": -1, "tilt": -1}
    updates = Counter()
    rotation = offset_mount()
    for item in session.events:
        seconds = (item.time_us - anchor) * 1e-6
        key = item.source
        if scenario == "combined" and key == "sun" and 6 <= seconds % 19 < 10:
            updates["omitted_sun"] += 1
            continue
        if scenario == "mount" or (scenario == "combined" and key == "tilt"):
            if scenario == "mount":
                change = rotation
            else:
                angle = np.deg2rad(0.45 * sin(2 * pi * 2.3 * seconds))
                change = attitude.exp([angle, 0, 0])
            item = replace(
                item, camera_vector=tuple(map(float, change @ item.camera_vector))
            )
            updates["changed_" + key] += 1
        arrival = item.time_us
        if scenario in ("combined", "transport"):
            arrival += latency(seconds)
            if arrival < latest[key]:
                updates["queued_" + key] += 1
                arrival = latest[key]
        latest[key] = arrival
        idx = bisect_left(session.stamps, arrival, lo=1)
        if idx >= len(session.stamps):
            updates["after_end_" + key] += 1
        else:
            packets[idx - 1].append(item)
    return Delivered(tuple(tuple(items) for items in packets), dict(updates))


def advance(session, reader, received):
    """Only delivery differs. Each update calls the previous observer unchanged."""
    if reader == "vision":
        return methods.advance(session, "vision", ())
    if reader == "steady":
        observer = estimator.Filter(
            session.stamps[0], session.initial, sun.DEVON, methods.CANDIDATES[reader]
        )
    elif reader == "anchored":
        observer = attitude.Attitude(
            session.stamps[0], session.initial, aiding.LATITUDE, sun_gain=0.075
        )
    else:
        raise ValueError("unknown direction reader")
    turns = []
    updates = []
    for stamp, delta, packet in zip(
        session.stamps[1:], session.turns, received.batches, strict=True
    ):
        result = observer.step(stamp, delta, packet)
        if not np.array_equal(result[:3, 3], delta[:3, 3]):
            raise ValueError("changed camera translation")
        turns.append(result)
        updates.append(
            float(np.linalg.norm(attitude.log(result[:3, :3] @ delta[:3, :3].T)))
        )
    return dict(
        path=methods.path(session.initial, turns),
        counts=dict(observer.counts),
        ages_us=observer.ages() if reader == "steady" else {},
        updates=dict(maximum_rad=max(updates, default=0.0), total_rad=sum(updates)),
    )


def evaluate(session, scenario):
    if scenario in methods.FAULTS:
        full = scenario == "no_vectors"
        values = methods.run(session, scenario, methods.ALL if full else READERS)
        entries = values["forecasts"]
        delta = original.verify_blind(session, entries) if full else None
        if scenario == "clean":
            control = schedule(session, "clean")
            for k, v in entries.items():
                if canonical(advance(session, k, control)) != canonical(v):
                    raise ValueError("unexpected clean delivery change")
        return dict(
            edits=values["edits"],
            events=values["events"],
            received=values["received"],
            estimates={k: entries[k] for k in READERS},
            round_trip_peak_m=delta,
            blind_digest=digest(canonical(entries)) if full else None,
        )
    received = schedule(session, scenario)
    return dict(
        edits=received.edits,
        events=received.identity(),
        received=received.counts(),
        estimates={k: advance(session, k, received) for k in READERS},
        round_trip_peak_m=None,
        blind_digest=None,
    )
