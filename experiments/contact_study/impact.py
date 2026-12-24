"""Remeasure non-tire contacts in the existing matched seven-plan comparison."""

from __future__ import annotations
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import time

import numpy as np

from rover_replay.records import canonical, digest, seal
from terrain_forecast import corpus
from terrain_forecast.fork import BRANCHES, generate, start

from .replay import THRESHOLD_N, roll


def contact_events(rig, trace):
    hit = trace.touch()
    sampled = trace.touch(endpoints_only=True)
    if np.any(sampled & ~hit):
        raise ValueError("lost tick-boundary contact")
    times = np.arange(hit.shape[1])[:, None] * 20 + np.arange(11)[None, :] * 2
    first = np.where(trace.force > THRESHOLD_N, times[None], 2**31 - 1).min((1, 2))
    coarse_first = np.where(sampled, times[:, -1][None], 2**31 - 1).min(1)
    records = []
    for i in np.flatnonzero(hit.any(-1)):
        peak = trace.force[i].argmax()
        part = int(trace.part[i].flat[peak])
        records.append(
            dict(
                plan=int(i),
                first_ms=int(first[i]),
                sampled_ms=int(coarse_first[i]) if sampled[i].any() else None,
                fine_ticks=int(hit[i].sum()),
                endpoint_ticks=int(sampled[i].sum()),
                peak_n=float(trace.force[i].flat[peak]),
                part=rig.model.geom(part).name or "payload",
            )
        )
    return records


def inspect(seed, split, index, trial, branch, batch, j, *, native, workers):
    rig, snap = start(trial, branch)
    if (
        not np.array_equal(trial.plans, batch["plans"][j])
        or not np.array_equal(snap.observation, batch["disparity"][j, branch])
        or not np.array_equal(snap.history.actions[0], batch["past"][j])
        or not np.array_equal(snap.history.encoder[0].astype("f4"), batch["encoder"][j])
        or not np.array_equal(snap.history.gyro[0].astype("f4"), batch["gyro"][j])
    ):
        raise ValueError(f"unmatched initial condition {seed}/{split}/{index}")
    tr = roll(rig, snap, trial.plans, native=native, workers=workers)
    coarse = tr.touch(endpoints_only=True).reshape(len(trial.plans), -1, 5).any(-1)
    tilt = tr.tilt()[:, 1:].reshape(len(trial.plans), -1, 5).max(-1)
    if (
        not np.array_equal(coarse, batch["touch"][j, branch])
        or not np.allclose(tr.path(), batch["path"][j, branch], rtol=0, atol=2e-7)
        or not np.allclose(tilt, batch["tilt"][j, branch], rtol=0, atol=2e-7)
    ):
        raise ValueError(f"solver replay differs for {index}/{branch}")
    checksum = hashlib.sha256()
    for value in (tr.qpos, tr.force, tr.part):
        checksum.update(value.tobytes())
    return dict(
        index=index,
        branch=branch,
        trace=checksum.hexdigest(),
        events=contact_events(rig, tr),
    )


def review(rows):
    contacts = [e for r in rows for e in r["events"]]
    coarse = [e for e in contacts if e["sampled_ms"] is not None]
    late = [e["sampled_ms"] - e["first_ms"] for e in coarse]
    if late and min(late) < 0:
        raise ValueError("late integration observation")
    return dict(
        any_contact=len(contacts),
        endpoint_contact=len(coarse),
        additional=len(contacts) - len(coarse),
        earliest_changed=int(np.count_nonzero(late)),
        delay_p95_ms=float(np.percentile(late, 95)) if late else None,
        delay_max_ms=max(late, default=None),
        peak_parts=dict(Counter(e["part"] for e in contacts)),
        fine_positive_ticks=sum(e["fine_ticks"] for e in contacts),
        endpoint_positive_ticks=sum(e["endpoint_ticks"] for e in contacts),
    )


def audit(root, split, *, native=True, workers=1, progress=None):
    r, entries, source = corpus.catalog(root, split)
    if r != corpus.specification(r["seed"], split, r["groups"], r["chunk"]):
        raise ValueError("solver environment changed")
    records = []
    begin = time.perf_counter()
    for entry in entries:
        batch = corpus.read(root / split, entry, split)
        for j in range(entry["count"]):
            i = entry["first"] + j
            trial = generate(r["seed"], split, i)
            for z in range(len(BRANCHES)):
                records.append(
                    inspect(
                        r["seed"],
                        split,
                        i,
                        trial,
                        z,
                        batch,
                        j,
                        native=native,
                        workers=workers,
                    )
                )
        if progress:
            progress(
                f"{len(records) // len(BRANCHES)}/{r['groups']} in {time.perf_counter() - begin:.2f}s"
            )
    return dict(
        scope="simulated-2ms-nontire",
        split=split,
        seed=r["seed"],
        source=source,
        groups=r["groups"],
        outcomes=len(records) * r["plans"],
        threshold_n=THRESHOLD_N,
        branches=BRANCHES,
        records=records,
        summary=review(records),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=("combined", "ranking"))
    p.add_argument("out", type=Path)
    p.add_argument("--serial-reference", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    report = audit(
        a.root,
        a.split,
        native=not a.serial_reference,
        workers=a.workers,
        progress=lambda s: print(s, flush=True),
    )
    raw = canonical(report)
    if a.verify:
        if a.out.read_bytes() != raw:
            raise ValueError("impact traces changed")
    else:
        seal(a.out, raw)
    print(digest(raw), report["summary"])


if __name__ == "__main__":
    main()
