"""Recompute per-job timing and optionally decode the retained preview pages."""

import argparse
import json
from pathlib import Path
import cv2 as cv
import numpy as np

from rover_replay.records import canonical, seal
from load_replay import JOBS, phase, review, NS


def check_ring(folder):
    slots = np.load(folder / "record.npy", allow_pickle=False)
    expected = {int(i) % 16: (int(i), int(n)) for i, _, _, n in slots}
    with (folder / "preview.bin").open("rb") as file:
        for page, (i, length) in expected.items():
            file.seek(page * 1024 * 1024)
            slot = int.from_bytes(file.read(8), "big")
            rgb = int.from_bytes(file.read(4), "big")
            depth = int.from_bytes(file.read(4), "big")
            if slot != i or rgb + depth != length or not 0 < length <= 1024 * 1024 - 16:
                raise ValueError("ring_header")
            for size, dtype in ((rgb, np.uint8), (depth, np.uint16)):
                image = cv.imdecode(
                    np.frombuffer(file.read(size), np.uint8), cv.IMREAD_UNCHANGED
                )
                if image is None or image.shape != (400, 640) or image.dtype != dtype:
                    raise ValueError("ring_decode")
    return len(expected)


def origins(meta, jobs):
    if ("schedule" in meta) != ("phase_ms" in meta):
        raise ValueError("incomplete_schedule")
    schedule = meta.get("schedule", "aligned")
    expected = {j.name: phase(j, schedule) for j in jobs}
    # Historical aligned runs lacked these two fields.
    supplied = meta.get("phase_ms", expected)
    if supplied != expected or any(type(t) is not int for t in supplied.values()):
        raise ValueError("phase_mismatch")
    return expected


def check(folder, *, ring=False):
    meta = json.loads((folder / "summary.json").read_bytes())
    jobs = JOBS if "grip" in meta["jobs"] else JOBS[:-1]
    offset = origins(meta, jobs)
    summary = review(folder, meta["seconds"], jobs)
    if summary != meta["jobs"]:
        raise ValueError("report_mismatch")
    events = []
    totals = dict(scheduled=0, completed=0, late=0, skipped=0)
    for job in jobs:
        row = summary[job.name]
        slot, start, end, _ = np.load(
            folder / (job.name + ".npy"), allow_pickle=False
        ).T
        period = job.period_ms * NS
        skipped = np.setdiff1d(np.arange(row["scheduled"]), slot, assume_unique=True)
        late = np.flatnonzero(end > (slot + 1) * period)
        missed = len(skipped) + len(late)
        if missed != row["late"] + row["skipped"]:
            raise ValueError("loss_accounting")
        for k in totals:
            totals[k] += row[k]
        for index in late:
            events.append(
                dict(
                    job=job.name,
                    slot=int(slot[index]),
                    event="late",
                    due_ms=offset[job.name] + int(slot[index]) * job.period_ms,
                    dispatch_ms=float(start[index] - slot[index] * period) / NS,
                    work_ms=float(end[index] - start[index]) / NS,
                )
            )
        for index in skipped:
            events.append(
                dict(
                    job=job.name,
                    slot=int(index),
                    event="skipped",
                    due_ms=offset[job.name] + int(index) * job.period_ms,
                )
            )
    return dict(
        scope="cpu-fixture-only",
        seconds=meta["seconds"],
        phase_ms=offset,
        totals=totals,
        fully_accounted=totals["scheduled"] == totals["completed"] + totals["skipped"],
        timing_clean=not events,
        events=sorted(events, key=lambda e: e["due_ms"]),
        decoded_pages=check_ring(folder) if ring else None,
        cpu_core_equivalent=sum(j["cpu_s"] for j in summary.values()) / meta["seconds"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--ring", action="store_true")
    p.add_argument("--output", type=Path)
    p.add_argument("--require-clean", action="store_true")
    args = p.parse_args()
    data = check(args.folder, ring=args.ring)
    if args.output:
        seal(args.output, canonical(data) + b"\n")
    print(canonical({k: v for k, v in data.items() if k != "events"}).decode())
    if args.require_clean and not data["timing_clean"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
