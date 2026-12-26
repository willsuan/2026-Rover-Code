"""Additional development-only controls. Keep discarded combinations reproducible."""

from __future__ import annotations

import math
import numpy as np

from .. import attitude, aiding
from . import observations, methods, estimator, sun


def fixed_gain(session, tilt, solar, anchor):
    observer = attitude.Attitude(
        session.stamps[0],
        session.initial,
        aiding.LATITUDE,
        tilt_gain=tilt,
        sun_gain=solar,
    )
    if not anchor:
        observer.reference = (session.stamps[0], sun.DEVON.direction(session.stamps[0]))
    increments = [
        observer.step(t, d, e)
        for t, d, e in observations.intervals(session, session.events)
    ]
    return methods.path(session.initial, increments)


def trend(session, slope, rate, offset, tilt):
    """Separate a constant azimuth offset and visual drift per metre.

    This diagnostic first filters tilt, then uses only the projected solar
    heading. Its large bias prior can hide genuine heading error at launch.
    """
    observer = attitude.Attitude(
        session.stamps[0], session.initial, aiding.LATITUDE, tilt_gain=tilt
    )
    p = np.diag([0.0, slope**2, offset**2])
    x = np.zeros(3)
    previous_time = session.stamps[0]
    h = np.array([1.0, 0.0, 1.0])
    rotation = session.initial
    increments = []
    for stamp, d, events in observations.intervals(session, session.events):
        before = observer.rotation
        observer.step(stamp, d, [v for v in events if v.source == "tilt"])
        ds = np.linalg.norm(d[:3, 3])
        elapsed = stamp - previous_time
        last = 0.0

        def advance(portion):
            nonlocal last, x, p
            step = (portion - last) * ds
            last = portion
            prop = np.eye(3)
            prop[0, 1] = step
            prop[1, 1] = math.exp(-step / 250)
            x = prop @ x
            p = prop @ p @ prop.T
            p[0, 0] += rate**2 * step
            p[1, 1] += (slope * 0.08) ** 2 * step

        for e in events:
            if e.source != "sun" or e.time_us <= previous_time:
                continue
            frac = (e.time_us - previous_time) / elapsed
            advance(frac)
            estimate = (
                before
                @ attitude.exp(attitude.log(before.T @ observer.rotation) * frac)
                @ e.camera_vector
            )
            wanted = sun.DEVON.direction(e.time_us)
            obs = np.rad2deg(
                math.atan2(
                    estimate[0] * wanted[1] - estimate[1] * wanted[0],
                    estimate[:2] @ wanted[:2],
                )
            )
            res = (obs - h @ x + 180) % 360 - 180
            if abs(res) > 20:
                continue
            var = 0.4**2
            s = h @ p @ h + var
            if abs(res) > 3 * math.sqrt(s):
                var *= res**2 / (9 * s)
            gain = p @ h / (h @ p @ h + var)
            x += gain * res
            x[1] = np.clip(x[1], -0.12, 0.12)
            p = (np.eye(3) - np.outer(gain, h)) @ p
        advance(1.0)
        r = attitude.exp([0, 0, np.radians(x[0])]) @ observer.rotation
        inc = d.copy()
        inc[:3, :3] = rotation.T @ r
        rotation = r
        increments.append(inc)
        previous_time = stamp
    return methods.path(session.initial, increments)


def diagnostics(session):
    for noise, tilt in (
        (0.035, 1.4),
        (0.012, 1.4),
        (0.06, 9.0),
        (0.12, 9.0),
        (0.012, 9.0),
        (0.035, 0.8),
        (0.05, 0.6),
    ):
        observer = estimator.Filter(
            session.stamps[0],
            session.initial,
            sun.DEVON,
            estimator.Options(noise_deg=noise, tilt_deg=tilt, bias_deg=0.0),
        )
        steps = [
            observer.step(t, d, events)
            for t, d, events in observations.intervals(session, session.events)
        ]
        yield f"yaw_{noise}_{tilt}", methods.path(session.initial, steps)
    for tilt, solar in (
        (0.075, 0.025),
        (0.075, 0.01),
        (0.01, 0.025),
        (0.01, 0.075),
        (0.001, 0.075),
        (0.075, 0.2),
    ):
        for anchor in (False, True):
            name = "anchored" if anchor else "mean_day"
            yield f"{name}_{tilt}_{solar}", fixed_gain(session, tilt, solar, anchor)
    for tilt in (0.075, 0.01):
        for slope, rate, offset in (
            (0.03, 0.02, 1.0),
            (0.0, 0.02, 1.0),
            (0.03, 0.02, 0.25),
            (0.03, 0.06, 1.0),
            (0.01, 0.01, 2.0),
            (0.01, 0.015, 0.5),
        ):
            yield (
                f"trend_{tilt}_{slope}_{rate}_{offset}",
                trend(session, slope, rate, offset, tilt),
            )
