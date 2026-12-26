"""Fit a released tool at most once, after choosing and checking the reference."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import cv2 as cv

from optical_release import reader as R
from pose_runtime import reader as fast, rotation as U
from release_reference import observer as A
from rover_replay.records import canonical

from . import reader as L, observer as H

METHODS = ("independent", *H.EXTRA)


class Single(H.Review):
    """A single control, with optional tool localization after the sensor gates."""

    def __init__(self, *args, centers, bank):
        super().__init__(*args, centers=centers)
        self.bank = bank
        self.candidates = []
        self.solved = False
        self.started = False

    def frame(self, change, arm=False):
        if not arm:
            raise ValueError("independent reference required")
        if change not in self.index:
            eyes = [A.F.shift(c, change) for c in self.cameras]
            self.index[change] = len(self.frames)
            self.candidates.append(eyes)
            diagnostic = A.B.check(
                eyes, self.depth, self.profile.arm if self.profile else None, self.q
            )
            self.frames.append(dict(change=asdict(change), arm=diagnostic))
        j = self.index[change]
        return j, self.frames[j]

    def accept(self, j, margin=None):
        if (
            self.solved
            or margin is not None
            or self.frames[j]["arm"]["reason"] != "consistent"
        ):
            raise ValueError("invalid single-pose review")
        view = fast.measure(self.candidates[j], self.depth, self.bank)
        pose = view["estimates"]["paired"]
        self.frames[j].update(
            pose=pose,
            status=view["status"],
            distance_mm=A.D.distance(pose, self.goal) if pose is not None else None,
            optical_radius_mm=A.C.radius(
                view, self.profile.optical if self.profile else None
            ),
            spread_mm=view["spread_mm"],
            spread_yaw_rad=view["spread_yaw_rad"],
        )
        self.solved = True
        return super().accept(j)

    def decide(self, method):
        if self.started or method not in METHODS:
            raise ValueError("one independent review per window")
        self.started = True
        # This also caches the plate for the adaptive raw check.
        _ = self.marks
        return super().decide(method)

    def result(self, *, detailed=False):
        raise ValueError("select a single method")


def observe(inputs, centers, method, bank):
    reader = Single(*inputs, centers=centers, bank=bank)
    decision = reader.decide(method)
    return dict(
        method=method,
        decision=decision,
        frames=reader.frames,
        solves=int(reader.solved),
        marker_mm=reader.goal.tolist(),
    )


def verify(result, reference):
    """Exact selected measurement, ignoring only the local memoization index."""
    decision = result["decision"]
    expected = reference["methods"][result["method"]]
    if (
        dict(decision, frame=None) != dict(expected, frame=None)
        or (decision["frame"] is None) != (expected["frame"] is None)
        or result["solves"] != int(expected["reason"] == "accepted")
    ):
        raise ValueError("single-pose decision changed")
    if decision["frame"] is not None:
        actual = result["frames"][decision["frame"]]
        frame = reference["frames"][expected["frame"]]
        target = frame if result["solves"] else {k: frame[k] for k in ("change", "arm")}
        if canonical(actual) != canonical(target):
            raise ValueError("single-pose measurement changed")


def review(folder, goal, method, bank):
    receipt, reference, name, centers, inputs = L.load(folder, goal)
    return dict(
        format="single-witness-diagnostic-v1",
        scope="synthetic",
        approval=False,
        capture_sha256=receipt,
        reference_sha256=reference,
        layout=name,
        **observe(inputs, centers, method, bank),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--marker-mm", type=float, nargs=2, required=True, metavar=("X", "Y")
    )
    p.add_argument("--verify", action="store_true")
    p.add_argument("--method", choices=METHODS, default="independent")
    p.add_argument("--maps", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    data = review(a.capture, a.marker_mm, a.method, U.Bank.build(cache=a.maps))
    print(R.save(a.output, canonical(data) + b"\n", a.verify), data["decision"])


if __name__ == "__main__":
    main()
