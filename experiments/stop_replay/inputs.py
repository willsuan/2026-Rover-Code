"""One rolling-tracker recording, without training or archive dependencies."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import numpy as np

from rover_replay.records import digest, parse
from rover_replay.progress import Linear
from rover_dynamics.run import Motor, PERIOD_MS
from rover_dynamics.scene import Contact, Patch, Scene
from trajectory_study.route import Route, LENGTH
from progress_study.evidence import observe, TICKS, TIMES

FIXTURE = Path(__file__).with_name("higher-4.json")
SHA256 = "5f0683ec86df33e2c57f66457586eb65f50f1a67c80ee3b64d58de3ed4cbdc9d"
SAMPLES = LENGTH * 5


@dataclass(frozen=True)
class Drive:
    scene: Scene
    motor: Motor
    reference: np.ndarray
    noise: np.ndarray
    commands: np.ndarray
    reach_cutoff: float
    cases: dict

    def warnings(self, poses):
        """Rescore only the unaltered tape, using its exact measurement noise."""
        if poses.shape != self.reference.shape:
            raise ValueError("pose count")
        x = observe(
            (poses[TICKS] + self.noise)[None], self.reference[None], self.commands[None]
        )
        state = Linear()
        series = []
        for i, ms in enumerate(TIMES):
            pose = x.measured[0, i]
            goal = x.goal[0]
            v = state.observe(pose, x.target[0, i], x.requests[0, i], goal)
            speed = float(
                np.float32(math.dist(pose[:2], goal[:2]) / (7.45 - int(ms) / 1000.0))
            )
            series.append((int(ms), v, speed))
        return dict(
            linear=next((ms for ms, v, _ in series if v > state.threshold), None),
            reach=next((ms for ms, _, v in series if v > self.reach_cutoff), None),
        )


def load(raw=None):
    data = FIXTURE.read_bytes() if raw is None else raw
    if digest(data) != SHA256:
        raise ValueError("stop example changed")
    obj = parse(data)
    ground = obj["ground"]
    scene = Scene(
        **{
            **ground,
            "payload_xy": tuple(ground["payload_xy"]),
            "contact": Contact(**ground["contact"]),
            "patches": tuple(Patch(**p) for p in ground["patches"]),
        }
    )
    motor = Motor(**{k: tuple(v) for k, v in obj["motor"].items()})
    track = Route(**obj["route"]).sample(np.arange(SAMPLES + 1) / 5)[0]
    noise = np.array(obj["noise"], dtype=float)
    commands = np.array(obj["commands"], dtype=float).repeat(5, axis=0)
    if (
        noise.shape != (len(TICKS), 3)
        or commands.shape != (SAMPLES, 2)
        or PERIOD_MS * 5 != 100
    ):
        raise ValueError("sampling")
    for a in (track, noise, commands):
        a.setflags(write=False)
    return Drive(
        scene, motor, track, noise, commands, obj["reach_cutoff"], obj["cases"]
    )
