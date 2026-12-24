"""Cross-check source acquisition, receipt and final-writer times on passive logs.

The motion CSV indexes requested ticks. Separate device-clock evidence is
needed to locate a delay. No inference from the shape of a response can
supply the missing timestamps.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from rover_dynamics.recording import sensor_rows
from rover_replay.brackets import ClockBrackets
from rover_replay.records import canonical, digest, identifier, natural, parse, seal

MS = 1_000_000
TICK = 20 * MS
SAMPLING = 5 * MS
WRITERS = ("left_apply", "right_apply")
SENSORS = ("wheels", "gyro")
STREAMS = WRITERS + SENSORS
CHECKS = {
    "issue_phase": (-SAMPLING, SAMPLING),
    **{s + "_delay": (0, TICK) for s in WRITERS},
    **{s + "_phase": (-SAMPLING, SAMPLING) for s in SENSORS},
    **{s + "_transport": (0, TICK) for s in SENSORS},
    "gyro_minus_wheels": (-SAMPLING, SAMPLING),
}
STATES = ("within", "early", "late", "uncertain", "missing")


def shape(record, fields):
    if type(record) is not dict or set(record) != set(fields):
        raise ValueError("unexpected timing fields")


def classify(bounds, limits):
    if bounds is None:
        return "missing"
    lo, hi = bounds
    lower, upper = limits
    if lo > hi:
        raise ValueError("reversed time interval")
    if hi < lower:
        return "early"
    if lo > upper:
        return "late"
    if lo >= lower and hi <= upper:
        return "within"
    return "uncertain"


def difference(left, right):
    if left is None or right is None:
        return None
    return left[0] - right[1], left[1] - right[0]


def clocks(entries):
    shape(entries, STREAMS)
    result = {}
    for key in STREAMS:
        c = entries[key]
        shape(c, ("device", "epoch", "anchors", "rate_ppm", "event"))
        expected = "first_output" if key in WRITERS else "acquisition"
        if c["event"] != expected:
            raise ValueError("receipt or acknowledgment cannot label the source event")
        identifier(c["device"])
        result[key] = ClockBrackets(c["epoch"], c["anchors"], rate_ppm=c["rate_ppm"])
    return result


def event(key, item, clock, previous, sequence, issue):
    if item is None:
        return None, None
    if type(item) is not list or len(item) != 4:
        raise ValueError("event requires sequence, epoch, device ns and host receipt")
    seq, epoch, tick, receive = map(natural, item)
    if key in WRITERS and seq != sequence:
        raise ValueError("output does not match requested sequence")
    if key in previous:
        prior = previous[key]
        if seq <= prior[0] or tick <= prior[1]:
            raise ValueError("duplicate or reversed device event")
    previous[key] = (seq, tick)
    lo, hi = clock.interval(epoch, tick)
    hi = min(hi, receive)
    if key in WRITERS:
        lo = max(lo, issue)
    if hi < lo:
        raise ValueError("source time disagrees with issue or receipt")
    return (lo, hi), (receive - hi, receive - lo)


def summary(rows):
    if not rows:
        raise ValueError("empty timing slice")
    out = {}
    for name, limits in CHECKS.items():
        counts = dict.fromkeys(STATES, 0)
        first = None
        low = high = None
        for i, row in enumerate(rows):
            value = row[name]
            state = classify(value, limits)
            counts[state] += 1
            if state != "within" and first is None:
                first = i
            if value is not None:
                low = value[0] if low is None else min(low, value[0])
                high = value[1] if high is None else max(high, value[1])
        out[name] = dict(
            counts=counts, first_exception=first, lowest_ns=low, highest_ns=high
        )
    return out


@dataclass(frozen=True)
class Audit:
    sidecar: str
    trace: str
    source: str
    rows: tuple

    def interval(self, first, count):
        if (
            type(first) is not int
            or type(count) is not int
            or first < 0
            or count < 1
            or first + count > len(self.rows)
        ):
            raise ValueError("invalid timing window")
        return summary(self.rows[first : first + count])

    def report(self):
        return dict(
            format="motion-clock-audit-1",
            source=self.source,
            sidecar=self.sidecar,
            trace=self.trace,
            scope="offline-timing-evidence",
            checks_ns=CHECKS,
            ticks=len(self.rows),
            summary=summary(self.rows),
            intervals_ns=self.rows,
        )


def audit(raw, timing, *, source):
    rows = sensor_rows(raw)
    profile = parse(timing)
    shape(
        profile,
        (
            "format",
            "source",
            "trace",
            "host",
            "epoch",
            "zero_ns",
            "first_sequence",
            "clocks",
            "ticks",
        ),
    )
    if (
        profile["format"] != "motion-clock-1"
        or source not in ("synthetic", "bench", "field")
        or profile["source"] != source
        or profile["trace"] != digest(raw)
        or type(profile["ticks"]) is not list
        or len(profile["ticks"]) != len(rows)
    ):
        raise ValueError("mismatched trace identity, origin or length")
    identifier(profile["host"])
    natural(profile["epoch"], 1)
    origin = natural(profile["zero_ns"])
    start = natural(profile["first_sequence"])
    mapping = clocks(profile["clocks"])
    previous = {}
    records = []
    last_issue = -1
    for i, (record, sample) in enumerate(zip(profile["ticks"], rows, strict=True)):
        shape(record, ("ms", "issued_ns", *STREAMS))
        label = natural(record["ms"])
        if label != sample[0] or label != int(rows[0, 0]) + 20 * i:
            raise ValueError("tick alignment")
        issued = natural(record["issued_ns"])
        if issued <= last_issue:
            raise ValueError("nonmonotone issue time")
        last_issue = issued
        expected = natural(origin + label * MS)
        end = natural(expected + TICK)
        sequence = natural(start + i)
        per_tick = {"issue_phase": (issued - expected, issued - expected)}
        times = {}
        for key in STREAMS:
            times[key], delay = event(
                key, record[key], mapping[key], previous, sequence, issued
            )
            if key in WRITERS:
                per_tick[key + "_delay"] = difference(times[key], (issued, issued))
            else:
                per_tick[key + "_phase"] = difference(times[key], (end, end))
                per_tick[key + "_transport"] = delay
        per_tick["gyro_minus_wheels"] = difference(times["gyro"], times["wheels"])
        records.append(per_tick)
    return Audit(digest(timing), digest(raw), source, tuple(records))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("trace", "timing", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--source", choices=("synthetic", "bench", "field"), required=True)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    result = audit(a.trace.read_bytes(), a.timing.read_bytes(), source=a.source)
    raw = canonical(result.report()) + b"\n"
    if a.verify:
        if a.output.read_bytes() != raw:
            raise ValueError("clock evidence changed")
    else:
        seal(a.output, raw)
    print(canonical({k: v["counts"] for k, v in summary(result.rows).items()}).decode())


if __name__ == "__main__":
    main()
