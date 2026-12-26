"""Compare camera support near treatment changes without opening surveyed poses."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from io import StringIO
from pathlib import Path

import numpy as np

from rover_replay.records import digest, seal

from ..trails import timing
from . import capture, faults, reader


GROUPS = ("unchanged", "corrected", "changed", "unusable")


def classify(a, b):
    if "unusable" in (a, b):
        return "unusable"
    if a != b:
        return "changed"
    return "unchanged" if a == "original" else "corrected"


def panel(records):
    """Partition intervals once. Other methods do not choose their comparisons."""
    history = records["adaptive"]["states"]
    if len(history) < 2 or not set(history) <= set(
        (*reader.AVAILABLE["adaptive"], "unusable")
    ):
        raise ValueError("invalid treatment history")
    rows = {m: records[m]["observations"] for m in reader.METHODS}
    if any(len(v) != len(history) for v in rows.values()):
        raise ValueError("different camera clocks")
    groups = defaultdict(list)
    for i, (previous, current) in enumerate(zip(history, history[1:]), 1):
        groups[classify(previous, current)].append(i)
    for group in GROUPS:
        indexes = groups[group]
        baseline = rows["raw"]
        for name, observations in rows.items():
            support = [observations[i]["supported"] for i in indexes]
            p10, median = (
                np.percentile(support, [10, 50]).round(2) if support else ("", "")
            )
            yield dict(
                treatment=group,
                reader=name,
                intervals=len(indexes),
                accepted=sum(observations[i]["accepted"] for i in indexes),
                gained_over_raw=sum(
                    observations[i]["accepted"] and not baseline[i]["accepted"]
                    for i in indexes
                ),
                lost_from_raw=sum(
                    baseline[i]["accepted"] and not observations[i]["accepted"]
                    for i in indexes
                ),
                attempts=sum(observations[i]["recovery"] for i in indexes),
                support_p10=p10,
                support_median=median,
            )


def run(root, references, folder, out, *, verify=False):
    timing.preflight()
    streams, _ = capture.inspect_split(root, references, folder, "eval")
    records = []
    for section in faults.EVALUATE:
        for view in faults.VIEWS:
            subset = {m: streams[section, view, m] for m in reader.METHODS}
            records.extend(
                dict(section=section, condition=view, **row) for row in panel(subset)
            )
    text = StringIO()
    writer = csv.DictWriter(text, fieldnames=records[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    blob = text.getvalue().encode("ascii")
    if verify:
        if out.read_bytes() != blob:
            raise ValueError("changed treatment table")
    else:
        seal(out, blob)
    return digest(blob)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "references", "folder", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
