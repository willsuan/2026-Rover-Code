"""A held request can veto a reading. It cannot supply a missing measurement."""

from __future__ import annotations

from math import hypot, sin
import numpy as np
from grip_depth.pair_review import fields
from release_reference import bridge as B
from rover_replay.manip.arm import NAMES
from rover_replay.records import finite, natural

METHODS = ("independent", "terminal", "tight", "history", "immediate")
MAX_WAIT_MS = 80
SYNC_MS = 8
TIGHT_MM = 1.5
LIMIT_MM = B.MAX_DISPLACEMENT_MM
VOTES = 3


def validate(record, epoch):
    fields(record, "names request samples")
    if record["names"] != list(NAMES):
        raise ValueError("joint ordering")
    command = record["request"]
    if command is not None:
        fields(command, "epoch provenance from_ms through_ms yaw_rad")
        if (
            natural(command["epoch"], 1) != epoch
            or command["provenance"] != "held_request"
            or natural(command["from_ms"]) > natural(command["through_ms"])
            or not finite(command["yaw_rad"])
            or abs(command["yaw_rad"]) > np.pi
        ):
            raise ValueError("invalid request record")
    packets = record["samples"]
    if type(packets) is not list or len(packets) > 5:
        raise ValueError("expected up to five joint samples")
    last = 0
    for sample in packets:
        fields(sample, "seq epoch ms error_ms arrival_ms status provenance q_rad")
        arrival = natural(sample["arrival_ms"])
        seq = natural(sample["seq"], 1, 5)
        stamp = natural(sample["ms"])
        error = natural(sample["error_ms"], 0, 2)
        if (
            seq <= last
            or stamp < error
            or arrival < stamp
            or natural(sample["epoch"], 1) != epoch
            or sample["status"] not in ("ok", "failed")
            or sample["provenance"] != "measured"
        ):
            raise ValueError("invalid joint packet")
        last = seq
        q = sample["q_rad"]
        if sample["status"] == "failed":
            if q is not None:
                raise ValueError("failed joint packet contains angles")
        elif type(q) is not list or len(q) != 5 or not all(map(finite, q)):
            raise ValueError("invalid measured angles")


def aligned(packet, depth):
    if packet is None:
        return "missing_feedback"
    j = packet["seq"] - 1
    if any(
        abs(packet["ms"] - s[j]["ms"]) + packet["error_ms"] + s[j]["error_ms"] > SYNC_MS
        for s in depth
    ):
        return "clock"
    if packet["status"] != "ok":
        return "failed_feedback"
    return "ok"


def chord(arm, q, setpoint):
    # Use the measured pose for the yaw lever arm. The commanded angle can
    # enter only this scalar discrepancy. It never enters forward kinematics.
    base = B.predict(arm, q).center + B.ORIGIN_MM
    radius = hypot(*base[:2])
    return 2 * radius * abs(sin(0.5 * (q[0] - setpoint)))


def status(reason, wait, *, recent=None, values=(), votes=0):
    return dict(
        reason=reason,
        wait_ms=wait,
        terminal_mm=recent,
        discrepancies_mm=list(values),
        votes=votes,
    )


def check(record, spec, arm):
    """Return measured joints and five policy diagnostics on the same packets."""
    validate(record, spec["epoch"])
    depth = spec["frames"]
    now = spec["now_ms"]
    if any(eye[-1]["ms"] != now or eye[-1]["error_ms"] != 0 for eye in depth):
        raise ValueError("expected a synchronized final exposure")
    samples = {p["seq"]: p for p in record["samples"]}
    last = samples.get(5)
    delay = max(0, last["arrival_ms"] - now) if last else MAX_WAIT_MS
    immediate = delay == 0
    issue = aligned(last, depth)
    if delay > MAX_WAIT_MS:
        issue = "timeout"
    if issue == "ok" and not arm.within(tuple(last["q_rad"])):
        issue = "joint_limit"
    wait = min(delay, MAX_WAIT_MS)
    decisions = {k: status(issue, wait) for k in METHODS}
    if not immediate:
        decisions["immediate"] = status("timeout", 0)
    if issue != "ok":
        return None, decisions
    measured = last["q_rad"]

    # Only packets available at the reporting deadline can contribute votes.
    # Sequence numbers alone are insufficient at 8 ms image spacing. Two
    # independently numbered packets can then match the same acquisition.
    usable = []
    end_ms = -1
    for p in samples.values():
        if (
            p["arrival_ms"] > now + wait
            or aligned(p, depth) != "ok"
            or not arm.within(tuple(p["q_rad"]))
        ):
            continue
        if p["ms"] - p["error_ms"] <= end_ms:
            raise ValueError("ambiguous feedback acquisition order")
        end_ms = p["ms"] + p["error_ms"]
        usable.append(p)

    # Matching a depth exposure does not imply that the acquisition itself
    # occurred during this held request. Keep the measured baseline available.
    command = record["request"]
    if (
        command is None
        or command["from_ms"] > min(v[0]["ms"] - v[0]["error_ms"] for v in depth)
        or command["through_ms"] < max(now, end_ms)
        or command["from_ms"] > last["ms"] - last["error_ms"]
    ):
        for k in METHODS[1:]:
            if k != "immediate" or immediate:
                decisions[k] = status("no_held_request", wait)
        return measured, decisions

    errors = [
        chord(arm, p["q_rad"], command["yaw_rad"])
        for p in usable
        if p["ms"] - p["error_ms"] >= command["from_ms"]
    ]
    final = errors[-1]
    votes = sum(v <= TIGHT_MM for v in errors)
    terminal = "ok" if final <= LIMIT_MM else "terminal_discrepancy"
    tight = "ok" if final <= TIGHT_MM else "tight_discrepancy"
    history = terminal
    if history == "ok":
        if len(errors) < VOTES:
            history = "missing_history"
        elif votes < VOTES:
            history = "history_discrepancy"
    for method, reason in (
        ("terminal", terminal),
        ("tight", tight),
        ("history", history),
    ):
        decisions[method] = status(
            reason, wait, recent=final, values=errors, votes=votes
        )
    if immediate:
        decisions["immediate"] = dict(decisions["history"])
    return measured, decisions


def apply(baseline, diagnostics):
    """No veto can promote or edit an optical result."""
    outputs = {}
    for method, d in diagnostics.items():
        if d["reason"] != "ok":
            outputs[method] = dict(
                state="withheld", reason=d["reason"], radius_mm=None, frame=None
            )
        elif baseline is None:
            raise ValueError("eligible joint packet has no reference review")
        else:
            outputs[method] = dict(baseline)
    return outputs
