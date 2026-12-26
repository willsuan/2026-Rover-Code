"""Review an already proposed optical transform using separate outer readings."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import numpy as np

from optical_release.reader import save
from rover_replay.records import canonical, digest, finite, natural, parse
from table_witness.measure import Change

from . import support as P

ISSUED = "14aa5abd1a504fa09364347d814b722de9e5d5cb92a25a721b9aacb75f49748d"
VETOES = ("any_point", "grouped", "strict", "hybrid", "strict_hybrid")
ACTIVE = (
    "sparse",
    "crowded",
    "missing_depth",
    "missing_history",
    "weak_support",
    "ambiguous",
    "supports_identity",
    "supports_correction",
)


def survey():
    raw = Path(__file__).with_name("survey.json").read_bytes()
    doc = parse(raw)
    if (
        digest(raw) != ISSUED
        or doc["scope"] != "synthetic"
        or doc["approval"] is not False
        or doc["format"] != "outer-depth-survey-v1"
    ):
        raise ValueError("unknown outer depth survey")
    return doc["pose"], P.plans(doc["pose"], doc["references"])


def active(candidate, prior):
    if candidate is None:
        ok = prior == "prior_hold"
    elif candidate.distance() <= P.ACTIVE_MM:
        ok = prior == "small_correction"
    elif prior in ACTIVE:
        return True
    else:
        ok = False
    if not ok:
        raise ValueError("mismatched prior observation")
    return False


def answer(evidence, prior):
    if evidence is None:
        return dict.fromkeys(VETOES, False)
    return P.policy(evidence, prior)


def assess(plan, depth, candidate, prior):
    if active(candidate, prior):
        evidence = P.diagnostic(plan, depth, candidate)
    else:
        evidence = None
    return dict(evidence=evidence, withdraw=answer(evidence, prior))


def clocks(times, outer):
    if (
        type(times) is not list
        or len(times) != P.BURST
        or any(not 8 <= b - a <= 40 for a, b in zip(times, times[1:]))
        or canonical([times, times]) != canonical(outer)
    ):
        raise ValueError("inconsistent exposure times")
    for stamp in times:
        natural(stamp)


def packet(times, plan, depth, candidate, prior):
    """A blinded sensor packet contains no outcome, labels or scenario tag."""
    active(candidate, prior)
    clocks(times, [times, times])
    return dict(
        format="outer-depth-packet-v1",
        scope="synthetic",
        approval=False,
        survey_sha256=ISSUED,
        width=plan.width,
        pixels_sha256=plan.spec()["pixels_sha256"],
        depth_sha256=digest(depth.astype("<f4").tobytes()),
        central_ms=times,
        outer_ms=[times, times],
        candidate=asdict(candidate) if candidate is not None else None,
        static_vote=prior,
    )


def decode(path, plans):
    raw = path / "packet.json"
    if raw.stat().st_size > 8192:
        raise ValueError("excessive measurement metadata")
    blob = raw.read_bytes()
    record = parse(blob)
    width = natural(record["width"], P.NATIVE, P.WIDE)
    if width not in plans:
        raise ValueError("unknown angular width")
    plan = plans[width]
    clocks(record["central_ms"], record["outer_ms"])
    points = path / "pixels.i32"
    values = path / "depth.f32"
    count = len(plan.pixels)
    if (
        points.stat().st_size != 4 * count
        or values.stat().st_size != 4 * P.BURST * count
        or points.read_bytes() != plan.pixels.astype("<i4").tobytes()
    ):
        raise ValueError("different ray order or depth shape")
    depth = np.frombuffer(values.read_bytes(), dtype="<f4").reshape(P.BURST, count)
    if np.isinf(depth).any() or np.any(depth <= 0):
        raise ValueError("invalid range")
    data = record["candidate"]
    if data is not None and (
        set(data) != {"xy_mm", "yaw_rad"} or not finite(*data["xy_mm"], data["yaw_rad"])
    ):
        raise ValueError("expected measured transform")
    proposed = Change(**data) if data is not None else None
    vote = record["static_vote"]
    expected = packet(record["central_ms"], plan, depth, proposed, vote)
    if canonical(expected) != canonical(record):
        raise ValueError("different outer depth measurement")
    return digest(blob), (plan, depth, proposed, vote)


def review(path, plans):
    identity, inputs = decode(path, plans)
    return dict(
        format="outer-depth-check-v1",
        scope="synthetic",
        approval=False,
        packet_sha256=identity,
        **assess(*inputs),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    _, plans = survey()
    result = review(a.packet, plans)
    print(save(a.output, canonical(result) + b"\n", a.verify))
    print(result["evidence"], result["withdraw"])


if __name__ == "__main__":
    main()
