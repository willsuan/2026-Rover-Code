"""Recreate projected commands and a separate forced support interruption."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from active_grasp import demo
from arm_futures import command_demo, interruptions
from grasp_revisit import recording as R
from rover_replay.records import canonical, digest

from . import study as S


def select(folder, readers, pilot):
    candidates = {
        k: []
        for k in (
            "projected_gain",
            "regression",
            "closer",
            "lost_hit",
            "vetoed_miss",
            "failed",
            "held",
            "completed",
        )
    }
    for part in ("matched", "appearance"):
        rows, _ = S.load(folder, part, readers, pilot)
        for row in rows:

            def add(label, weight=0.0):
                candidates[label].append((weight, part, row))

            if row["reference"]["status"] == "held":
                add("held")
                continue
            if any(not v["verified"] for v in S.all_results(row)):
                add("failed")
            before = S.result(row, "state")
            after = S.result(row, "projected")
            if not after or not after["verified"]:
                continue
            add("completed")
            new = after["error_mm"]
            if S.withheld(row, "strict"):
                add("vetoed_miss" if new > 5 else "lost_hit", new if new > 5 else -new)
            if before and before["verified"]:
                old = before["error_mm"]
                if old > 5 >= new:
                    add("projected_gain", old - new)
                elif old <= 5 < new:
                    add("regression", new - old)
                elif old > new + 1.0e-5:
                    add("closer", old - new)
    used = set()
    have_success = False
    for label, items in candidates.items():
        if label == "completed" and have_success:
            continue
        for _, part, row in sorted(items, key=lambda v: -v[0]):
            i = row["index"]
            if (part, i) not in used:
                used.add((part, i))
                if (S.result(row, "projected") or {}).get("verified"):
                    have_success = True
                yield part, i, label, row
                break


def interrupted(item, d, prefix):
    """One extra intervention has no role in the sample or its success rate."""
    with interruptions.intervention("slip"):
        result, witness = S.trial.launch(item, d)
        key = digest(canonical(result))
        trace, impact = demo.replay(item, d, key)
    if (
        not prefix
        or canonical(prefix) != canonical(S.trial.prefix(result))
        or witness is None
        or result["outcome"] == "verified"
    ):
        raise ValueError("expected an independently stopped grip with identical lift")
    return dict(
        condition="forced_low_friction",
        included_in_score=False,
        trigger_ms=interruptions.trigger(result["trace"], "slip"),
        transfer=key,
        witness=witness["phase"],
        reason=result["reason"],
        trace=trace[len(prefix) :],
        impact=impact,
        elapsed_ms=result["elapsed_ms"],
    )


def illustrate(root, part, i, kind, expected, readers, pilot, verify, include_fault):
    item = S.fixture(part, i, pilot)
    row, full = S.run(i, item, readers)
    S.validate(row)
    if expected is not None and canonical(row) != canonical(expected):
        raise ValueError("different choices or observed outcomes")
    scene, decisions, bank, reference = full
    name = f"direct-{part}-{i}"
    ref = reference.row
    choices = dict(ref["choices"])
    for method in S.EXTRA:
        if method in row["indices"]:
            d = decisions[method].release
            choices[method] = dict(
                index=row["indices"][method],
                landing=list(d.landing.offset_m),
                turn=d.landing.turn_rad,
            )
    enlarged = replace(
        reference,
        bank=bank,
        row=dict(ref, choices=choices, rollouts=S.all_results(row)),
    )
    entry = command_demo.episode(
        item,
        enlarged,
        readers.original,
        readers.short.bundle.model,
        kind,
        name,
        root,
        verify,
    )
    space = None
    if scene.poses:
        diagram = S.D.domain(scene.source, scene.poses, scene.obstacles)
        points, reason = S.D.nearest(diagram, decisions["projected"].request_mm)
        space = dict(
            disks_mm=diagram.disks.tolist(),
            forbidden_xyxy_mm=diagram.boxes.tolist(),
            margin_mm=S.D.MARGIN,
            supported=diagram.supported,
            ordered_mm=[point.tolist() for point in points],
            status=reason,
        )
    fault = None
    if include_fault and (S.result(row, "projected") or {}).get("verified"):
        fault = interrupted(item, decisions["projected"].release, reference.prefix)
    overlay = dict(
        format="projected-release-overlay-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        id=name,
        kind=kind,
        episode_sha256=entry["sha256"],
        condition=space,
        measurements=row["observed"],
        withheld={k: S.withheld(row, k) for k in S.ABSTAIN},
        indices=row["indices"],
        intervention=fault,
    )
    filename = name + "-projection.json"
    sha = R.save(root / filename, canonical(overlay) + b"\n", verify)
    return dict(
        **entry, overlay=filename, overlay_sha256=sha, forced_slip=fault is not None
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    S.arguments(p)
    p.add_argument("--archive", type=Path)
    p.add_argument("--part", choices=("matched", "appearance"))
    p.add_argument("--index", type=int)
    a = p.parse_args()
    readers = S.Readers.load()
    if a.archive and a.part is None and a.index is None:
        cases = select(a.archive, readers, a.pilot)
    elif a.part is not None and a.index is not None and a.archive is None:
        cases = [(a.part, a.index, "requested", None)]
    else:
        p.error("supply either --archive or --part and --index")
    entries = []
    for part, i, label, row in cases:
        entry = illustrate(
            a.root,
            part,
            i,
            label,
            row,
            readers,
            a.pilot,
            a.verify,
            include_fault=not any(v["forced_slip"] for v in entries),
        )
        print(entry, flush=True)
        entries.append(entry)
    doc = dict(
        format="projected-release-examples-v1",
        scope="synthetic",
        approval=False,
        pilot=a.pilot,
        episodes=entries,
        profiles=[readers.original.key, S.E.PROFILE],
    )
    print(R.save(a.root / "index.json", canonical(doc) + b"\n", a.verify))


if __name__ == "__main__":
    main()
