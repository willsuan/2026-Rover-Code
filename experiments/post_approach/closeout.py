"""Can a precise final observation conceal a contact during the approach?

Post hoc only. A complete event feed here is an optimistic software fixture
constructed from the independent solver trace, not a sensor on the rover.
"""

from __future__ import annotations

from pathlib import Path
import argparse
from collections import Counter
import numpy as np

from contact_study.replay import THRESHOLD_N
from rover_replay import passage as p
from rover_replay.clock import Stamp
from rover_replay.records import canonical, digest, seal
from . import archive, mission


def encode(force):
    if (
        force.ndim != 2
        or force.shape[1] != p.SAMPLES
        or not len(force)
        or not np.isfinite(force).all()
        or np.min(force) < 0
    ):
        raise ValueError("invalid solver force")
    return (force > THRESHOLD_N) @ (1 << np.arange(p.SAMPLES))


def review(trip, events, decision, held, *, missing=None):
    if len(events) != trip.count:
        raise ValueError("incomplete event source")
    stream = p.Passage(trip)
    for k, bits in enumerate(events, 1):
        end = trip.begin_ms + k * p.PERIOD_MS
        if k == missing:
            continue
        receipt = p.Receipt(
            trip, k, Stamp(trip.epoch, end, 1), end + 8, p.FULL, int(bits), True
        )
        if not stream.add(receipt):
            break
    now = trip.stop_ms + mission.DELAY
    terminal = p.Terminal(
        trip,
        Stamp(trip.epoch, trip.stop_ms, 1),
        now,
        decision["expires_ms"],
        not decision["reason"],
        held,
    )
    return stream.close(terminal, now_ms=now)


def evaluate(row, arm, force):
    info = row["arms"][arm]
    camera = info["checks"]["wide"]
    decision = info["outcome"]["wide"]
    req = row["scene"]["request"]
    key = p.Trip(
        req["run"] + "-" + arm,
        1,
        req["epoch"],
        "solver-2ms",
        2000,
        req["stop_ms"],
        req["marker"],
    )
    bits = encode(force)
    alert = bool(bits.any())
    hit = bool((bits & (1 << (p.SAMPLES - 1))).any())
    result = review(key, bits, camera, info["summary"]["first_hold"] is not None)
    expected = info["summary"]["impact"]["first_ms"]
    clear = result.current(key, key.stop_ms + mission.DELAY)
    if (
        alert != decision["strike"]
        or result.event_ms != (key.begin_ms + expected if alert else None)
        or clear != (decision["indicated"] and not alert)
        or (decision["success"] and not clear)
    ):
        raise ValueError("route and terminal records disagree")
    return dict(
        index=row["index"],
        reason=result.reason or "complete",
        event_ms=expected,
        peak_n=float(force.max()),
        endpoint=hit,
        indicated=decision["indicated"],
        success=decision["success"],
        complete=clear,
        missed_by_slow=alert and not hit,
        incorrect=decision["incorrect"],
        remaining=clear and not decision["success"],
    )


def summarize(rows):
    fields = (
        "indicated",
        "success",
        "complete",
        "missed_by_slow",
        "incorrect",
        "remaining",
    )
    return dict(
        n=len(rows),
        **{k: sum(int(r[k]) for r in rows) for k in fields},
        reasons=dict(Counter(r["reason"] for r in rows)),
        strikes=sum(int(r["event_ms"] is not None) for r in rows),
        flagged_examples=[r for r in rows if r["incorrect"] or r["missed_by_slow"]],
    )


def audit(root, part):
    source = archive.stored(root, part)
    data = {k: [] for k in mission.ARMS}
    for row, raw in source.read():
        for j, k in enumerate(mission.ARMS):
            data[k].append(evaluate(row, k, raw["peak"][j]))
    return dict(
        source=source.inventory()[1],
        arms={k: summarize(v) for k, v in data.items()},
        decisions=digest(canonical(data)),
    )


def run(root, out, *, verify=False, progress=None):
    reports = {}
    for part in archive.SIZES:
        reports[part] = audit(root, part)
        if progress:
            progress(part)
    raw = (
        canonical(
            dict(
                format="passage-audit-1",
                scope="solver-events-only",
                code=digest(Path(__file__).read_bytes()),
                gate=digest(Path(p.__file__).read_bytes()),
                parts=reports,
            )
        )
        + b"\n"
    )
    if verify:
        if out.read_bytes() != raw:
            raise ValueError("event audit mismatch")
    else:
        seal(out, raw)
    return digest(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", action="store_true")
    print(run(**vars(parser.parse_args()), progress=lambda x: print(x, flush=True)))
