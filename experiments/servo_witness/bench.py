"""Time the veto and a single gated review on fixed paired replay files."""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2 as cv
from grip_recourse.bench import timed, describe
from optical_release import reader as R
from rover_replay.records import canonical, digest, parse
from pose_runtime import rotation as U
from witness_layout import single

from . import reader as L, tracking as J

METHODS = ("independent", "history", "prefix")
CASES = ("nominal", "moved", "coupled", "common")


def select(window, feedback, method, bank):
    packet = feedback if method != "independent" else dict(feedback, request=None)
    q, diagnostics = J.check(packet, window.clock, window.profile.arm)
    key = "independent" if method == "independent" else "history"
    why = diagnostics[key]["reason"]
    if why != "ok":
        return dict(decision=L.A.withheld(why), frames=[])
    if method == "prefix":
        args = (*window.inputs, q, window.marker, window.profile)
        return single.observe(args, window.centers, "independent", bank)
    return window.original(q)


def verify(observed, reference, method):
    key = "independent" if method == "independent" else "history"
    target = reference["methods"][key]
    answer = observed["decision"]
    if answer != target:
        raise ValueError("timed servo decision changed")
    if answer["reason"] == "accepted":
        expected = reference["original"]["frames"][target["frame"]]
        if canonical(observed["frames"][answer["frame"]]) != canonical(expected):
            raise ValueError("timed observation changed")


def measure(path, goal, expected, bank, n):
    _, _, window, feedback = L.load(path, goal)
    if canonical(window.evaluate(feedback)) != canonical(expected):
        raise ValueError("wrong servo timing inputs")
    clocks = {k: [] for k in METHODS}
    veto = []
    for j in range(101):
        _, dt = timed(lambda: J.check(feedback, window.clock, window.profile.arm))
        if j:
            veto.append(dt)
    for j in range(n + 1):
        i = j % len(METHODS)
        for name in METHODS[i:] + METHODS[:i]:
            outcome, dt = timed(lambda: select(window, feedback, name, bank))
            verify(outcome, expected, name)
            if j:
                clocks[name].append(dt)
    return dict(
        veto=describe(veto), combined={k: describe(v) for k, v in clocks.items()}
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("demo", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    index = parse((a.demo / "index.json").read_bytes())
    episode = index["episodes"][0]
    raw = (a.demo / episode["file"]).read_bytes()
    if digest(raw) != episode["sha256"]:
        raise ValueError("changed episode")
    record = parse(raw)
    goal = record["marker_world_mm"]
    bank = U.Bank.build(cache=False)
    readings = {}
    for k in CASES:
        observation = record["observations"][k]
        readings[k] = measure(
            a.demo / observation["capture_folder"],
            goal,
            observation["result"],
            bank,
            2 if a.quick else 12,
        )
    doc = dict(
        format="held-servo-timing-v1",
        scope="synthetic",
        approval=False,
        episode=episode,
        quick=a.quick,
        times=readings,
    )
    print(R.save(a.output, canonical(doc) + b"\n", False))


if __name__ == "__main__":
    main()
