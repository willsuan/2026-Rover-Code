"""Produce time-aligned synthetic receipts for a parked terminal inspection."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

from rover_replay.camera import Post
from rover_replay.clock import Stamp
from rover_replay.geometry import Pose
from rover_replay.horizon import Up
from rover_replay.records import natural

from rover_dynamics.episodes import HISTORY
from trajectory_study.simulate import TICKS

from . import arrival, optics, region


@dataclass(frozen=True)
class Scene:
    request: arrival.Request
    post: Post
    exposure: optics.Exposure
    key: int


def draw(seed, index, route, *, stress=False):
    natural(seed, 0, 2**32 - 1)
    natural(index, 0, 2**32 - 1)
    rng = np.random.default_rng([seed, 1201, index])
    nominal = region.mapped(route)
    shift = rng.normal(size=2) * (0.195 if stress else 0.067)
    height = rng.uniform(0.5, 1.5)
    yaw = rng.uniform(-math.pi, math.pi)
    marker = int(rng.integers(50))
    request = arrival.Request(
        f"capture-{seed}-{index}",
        marker,
        tuple(map(float, nominal)),
        3,
        1,
        (HISTORY + TICKS) * arrival.PERIOD,
    )
    post = Post(*map(float, nominal + shift), height, yaw, marker)
    scale = 2.0 if stress else 1.0
    exposure = optics.Exposure(
        brightness=rng.uniform(0.34, 1.1),
        sigma_px=rng.uniform(0.065, 0.155) * scale,
        missing=rng.uniform(0.012, 0.14) * scale,
        bias_px=float(np.clip(rng.normal(0.0, 0.035) * scale, -2.0, 2.0)),
        blur_px=rng.uniform(0.28, 0.56) * scale,
    )
    return Scene(request, post, exposure, int(rng.integers(2**32)))


def record(trace, scene: Scene, device, *, start=2000, latency_ms=12):
    """The recorded observations may enter the check. Scene and trace may not."""
    natural(start)
    natural(latency_ms)
    count = arrival.SAMPLES
    end = len(trace.pose) - 1
    if end < count:
        raise ValueError("insufficient motion updates")
    rng = np.random.default_rng([scene.key, 193])
    # A shared per-stop offset, then independent reading noise in each sample.
    pose_bias = rng.normal(size=3) * [0.006, 0.006, 0.004]
    wheel_bias = rng.normal(size=6) * 0.012
    yaw_bias = rng.normal() * 0.003
    force_bias = rng.normal(size=3) * 0.015
    track = []
    views = []
    stamps = []
    for t in range(end + 1 - count, end + 1):
        stamp = Stamp(scene.request.epoch, start + arrival.PERIOD * t, 1)
        loc = trace.pose[t] + pose_bias + rng.normal(size=3) * [0.002, 0.002, 0.0015]
        rates = trace.rates[t] + wheel_bias + rng.normal(size=6) * 0.04
        yaw = trace.twist[t, 2] + yaw_bias + rng.normal() * 0.01
        track.append(
            arrival.Sample(
                scene.request.run,
                stamp,
                Pose(*map(float, loc)),
                tuple(map(float, rates)),
                float(yaw),
                tuple(map(float, trace.commands[t - 1])),
            )
        )
        if end - t not in (0, 3, 6):
            continue
        seq = len(views) + 1
        row = trace.qpos[t]
        g = 9.807 * optics.chassis(row)[2] + force_bias + rng.normal(size=3) * 0.013
        up = Up(stamp, tuple(map(float, g)))
        pixels = np.random.default_rng([scene.key, 267, seq])
        frame = optics.capture(
            device, row, (scene.post,), stamp, seq, pixels, scene.exposure
        )
        view = arrival.Packet(
            scene.request.run, device.serial, frame, up, stamp.ms + latency_ms
        )
        stamps.append(view.fingerprint())
        views.append(view)
    return arrival.Evidence(tuple(views), tuple(stamps), tuple(track))


def estimate(
    scene, tape, device, *, delay=26, rule="bracket", held=False, observer="checked"
):
    now = scene.request.stop_ms + natural(delay)
    return arrival.check(
        scene.request,
        tape,
        device.horizon,
        now=now,
        held=held,
        rule=rule,
        observer=observer,
    )


def departure(course, scene, *, delay=26):
    """Reproduce the same zero-request settling sequence used by the study."""
    from rover_dynamics.run import Rig, Motor, Trace

    rig = Rig(course.ground, Motor(**course.motor))
    states = []
    for t in range(HISTORY):
        state = rig.tick(0.0, 0.0)
        if t >= HISTORY - arrival.SAMPLES - 1:
            states.append(state)
    trace = Trace.stack([(0.0, 0.0)] * arrival.SAMPLES, states)
    request = replace(
        scene.request,
        run=scene.request.run + "-first",
        stop_ms=HISTORY * arrival.PERIOD,
        prior=None,
    )
    # Separate optical and feedback noise between early and terminal views.
    start = replace(scene, request=request, key=scene.key ^ 0x39BB)
    crop = optics.lens("crop")
    tape = record(
        trace, start, crop, start=(HISTORY - arrival.SAMPLES) * arrival.PERIOD
    )
    now = HISTORY * arrival.PERIOD + delay
    return request, tape, arrival.sight(request, tape, crop.horizon, now=now)
