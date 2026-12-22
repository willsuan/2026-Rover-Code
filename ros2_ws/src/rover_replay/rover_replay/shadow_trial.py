"""Radio shadow and independent local health fixtures for the post approach."""

from __future__ import annotations

from dataclasses import replace

from .clock import Stamp
from .supervision import Status, Segment


PROFILES = (
    "off",
    "required",
    "bounded",
    "flapping",
    "early",
    "time",
    "edge",
    "reserve",
    "hot",
    "frozen",
    "stop_path",
    "stop",
    "writer",
    "cancel",
    "blind",
    "no_start",
    "no_power",
    "fix",
    "stall",
)


class ShadowTrial:
    """The simulated radio field can depend on position. Status never includes pose."""

    def __init__(self, run, task, mode):
        if mode not in PROFILES or mode == "off":
            raise ValueError("unknown supervision trial")
        self.mode = mode
        west = 11.0 if mode == "edge" else 8.0
        self.segment = Segment(
            run.run_id,
            run.epoch,
            f"post-{task.marker_id}",
            1,
            task.hint,
            (west, 0.0, 18.3, 14.1),
            0 if mode == "required" else 600 if mode == "time" else 25000,
        )
        self.loss = None
        self.trip = None
        self.status = None
        self.lost_ticks = 0
        self.lost_request_ticks = 0
        self.outside_ticks = 0
        self.prohibited = 0
        self.nominal = mode in ("bounded", "flapping")

    def measure(self, ms, pose, data):
        mode = self.mode
        if self.loss is None and (
            pose.x >= 11.95 or mode == "early" and ms >= 3000 or mode == "no_start"
        ):
            self.loss = ms
        elapsed = ms - self.loss if self.loss is not None else -1
        up = (
            elapsed < 0
            or mode in ("flapping", "time")
            and elapsed >= 240
            and (elapsed // 280) % 2 == 1
        )
        active = elapsed >= 300
        if active and self.trip is None:
            self.trip = ms
        if not (active and mode == "frozen"):
            self.status = Status(
                Stamp(1, ms, 1 if ms else 0),
                up,
                10.0
                if (active and mode == "reserve") or mode == "no_power"
                else 160 - ms / 1000.0,
                not (active and mode == "hot"),
                not (active and mode == "stop_path"),
            )
        if active and mode == "blind":
            scan = data.scan.metres.copy()
            scan[0] = float("nan")
            data = replace(data, scan=replace(data.scan, metres=scan))
        if active and mode == "fix":
            data = replace(data, fix=None)
        return replace(
            data,
            status=self.status,
            link=data.link and not (active and mode == "writer"),
            external_stop=data.external_stop or (active and mode == "stop"),
            cancel=data.cancel or (active and mode == "cancel"),
        )

    def score(self, ms, pose, requested, body):
        # Evaluate physical footprint against the true simulated pose. No policy data.
        if self.loss is None:
            return
        x0, y0, x1, y1 = self.segment.bounds
        if not self.status.c2:
            self.lost_ticks += 1
            self.lost_request_ticks += int(requested)
        if not requested:
            return
        outside = min(pose.x - x0, pose.y - y0, x1 - pose.x, y1 - pose.y) <= body.radius
        self.outside_ticks += int(outside)
        violation = (
            outside
            or ms - self.loss >= self.segment.limit_ms
            or self.mode
            in ("reserve", "hot", "stop_path", "writer", "stop", "cancel", "blind")
            and self.trip is not None
            or self.status.stamp.age(ms, 1) >= 80
        )
        self.prohibited += int(violation)

    def summary(self):
        return dict(
            mode=self.mode,
            loss_ms=self.loss,
            challenge_ms=self.trip,
            unreachable_ticks=self.lost_ticks,
            moving_request_unreachable_ticks=self.lost_request_ticks,
            outside_ticks=self.outside_ticks,
            prohibited_ticks=self.prohibited,
            nominal_case=self.nominal,
        )
