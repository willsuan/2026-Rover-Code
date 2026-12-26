"""Include inactive checks in branch-specific post-release and total CPU costs."""

from __future__ import annotations
import argparse
from pathlib import Path
from statistics import fmean
from rover_replay.records import canonical, digest, parse
from static_witness import trial as T

from . import timing


def describe(entries, key):
    if key not in T.CASES:
        raise ValueError("unknown surface condition")
    granted = [v for v in entries if v["preparation"] is not None]
    if not granted:
        raise ValueError("no observed release")
    stages = [v["cases"][key] for v in granted if key in v["cases"]]
    n = len(granted)
    means = {
        k: sum(stage["times"][k][0] for stage in stages) / n
        for k in ("original", "cold", "warm")
    }
    setup = (
        0.0
        if key.startswith("missing_")
        else fmean(v["preparation"][0] for v in granted)
    )
    return dict(
        windows=n,
        compared=len(stages),
        usable=sum(int(stage["usable"]) for stage in stages),
        cpu_ms=dict(**means, charged=means["warm"] + setup),
    )


def report(folder):
    raw = (folder / "equality.json").read_bytes()
    info = parse(raw)
    if info["format"] != "surface-runtime-equality-v1":
        raise ValueError("wrong surface trial")
    entries = [
        parse((folder / part / "timing" / f"{i:04d}.json").read_bytes())
        for part in T.G.TEST
        for i in range(info["groups"][part]["starts"])
    ]
    # Recheck the published aggregate. Use audit --summarize first to
    # validate individual controls against the underlying observation ledger.
    expected = canonical(timing.report(entries, digest(raw))) + b"\n"
    if expected != (folder / "timing.json").read_bytes():
        raise ValueError("different aggregate timings")
    return {key: describe(entries, key) for key in T.CASES}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audit", type=Path)
    args = p.parse_args()
    print("case active windows usable original_ms cold_ms prepared_ms charged_ms")
    for key, values in report(args.audit).items():
        print(
            key,
            values["compared"],
            values["windows"],
            values["usable"],
            *(f"{v:.3f}" for v in values["cpu_ms"].values()),
        )


if __name__ == "__main__":
    main()
