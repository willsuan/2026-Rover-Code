"""Evaluate the registered fallback while fitting the optical pose at most once."""

from __future__ import annotations
import argparse
from pathlib import Path
import cv2 as cv
from optical_release import reader as R
from rover_replay.records import canonical

from . import capture, bridge, observer as A


def observe(cameras, depth, slides, images, q, goal, profile):
    reader = A.Review(cameras, depth, slides, images, q, goal, profile)
    arm = bridge.check(cameras, depth, profile.arm if profile else None, q)
    # Select by the gripper before fitting a tool pose or comparing a goal.
    branch = "raw" if arm["reason"] == "consistent" else "independent"
    decision = reader.decide(branch)
    if len(reader.frames) > 1:
        raise ValueError("unexpected second pose solve")
    return dict(
        branch=branch,
        original_bridge=arm,
        marker_mm=reader.goal.tolist(),
        decision=decision,
        frames=reader.frames,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--marker-mm", type=float, nargs=2, required=True, metavar=("X", "Y")
    )
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    key, spec, depth, _, receipt, images, q = capture.load(a.capture)
    if spec["source"] != "synthetic":
        p.error("this fallback requires the synthetic profile")
    data = dict(
        format="receiving-reference-fallback-v1",
        scope="synthetic",
        approval=False,
        capture_sha256=key,
        references_sha256=receipt,
        **observe(
            spec["cameras"],
            depth,
            spec["jaw"],
            images,
            q,
            a.marker_mm,
            A.Profile.issued(),
        ),
    )
    print(R.save(a.output, canonical(data) + b"\n", a.verify), data["decision"])


if __name__ == "__main__":
    main()
