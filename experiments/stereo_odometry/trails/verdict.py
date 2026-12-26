"""Recheck the source clips and report every gate, including any failure."""

from __future__ import annotations

import argparse
from pathlib import Path

from rover_replay.records import canonical, digest, parse
from . import measure, record as r, timing


def read(path):
    source = path.read_bytes()
    data = parse(source)
    if source != canonical(data):
        raise ValueError("noncanonical report")
    return data, digest(source)


def checked_times(raw, expected, name, sections):
    timed, key = read(raw)
    if (
        timed["format"] != "stereo-trails-elapsed-1"
        or timed["pilot"]
        or timed["order"] != name
        or timed["source"] != expected
        or timed["opencv"]["reported"] != 1
    ):
        raise ValueError("timing identity or order")
    result = timing.summary(timed["ns"], count=len(sections))
    if result != timed["overall"]:
        raise ValueError("modified timing summary")
    by = {
        str(n): timing.summary(timed["ns"][i * 4 : i * 4 + 4], count=1)
        for i, n in enumerate(sections)
    }
    if by != timed["sections"]:
        raise ValueError("timing association")
    return dict(digest=key, overall=result, sections=by)


def audit_timing(clock, first, second):
    source, h = read(clock)
    if (
        source["format"] != "stereo-trails-timing-1"
        or source["pilot"]
        or source["sections"] != [r.identity(r.route(i)) for i in r.ALL]
        or source["clip"] != 16
        or len(source["records"]) != 4 * len(r.ALL)
        or source["driver"] != digest(Path(timing.__file__).read_bytes())
    ):
        raise ValueError("timing scope")
    expected = []
    for n in r.ALL:
        route = r.route(n)
        for seq in timing.earlier.clips(
            range(route.first, route.last + 1), route.last - route.first + 1
        ):
            expected.append((n, seq[0], seq[-1]))
    if [(v["section"], v["first"], v["last"]) for v in source["records"]] != expected:
        raise ValueError("wrong timing clips")
    return dict(
        source=h,
        first=checked_times(first, h, "reference", r.ALL),
        second=checked_times(second, h, "reduced", r.ALL),
    )


def decide(root, folder, calibration, expected, results, clock, first, second):
    if measure.fit(root, folder, calibration, True) != expected:
        raise ValueError("scale identity")
    confirmed = {}
    gates = {}
    for n in r.ALL:
        key = measure.assess(root, folder, n, calibration, expected, results, True)
        report, h = read(results / f"{n:02d}-report.json")
        if h != key:
            raise ValueError("mismatched report")
        confirmed[str(n)] = h
        if n in r.NEW:
            gates[str(n)] = report["criteria"]
    cost = audit_timing(clock, first, second)
    for kind in ("first", "second"):
        gates[kind] = cost[kind]["overall"]["criteria"]
    return dict(
        format="stereo-trails-decision-1",
        calibration=expected,
        reports=confirmed,
        timing=cost,
        criteria=gates,
        passes=all(all(k.values()) for k in gates.values()),
        approval=False,
        scope="offline-camera-comparison",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "root",
        "folder",
        "calibration",
        "results",
        "clock",
        "first",
        "second",
        "out",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--expected", required=True)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    doc = decide(
        a.root,
        a.folder,
        a.calibration,
        a.expected,
        a.results,
        a.clock,
        a.first,
        a.second,
    )
    print(r.write(a.out, canonical(doc), a.verify), doc["passes"], flush=True)


if __name__ == "__main__":
    main()
