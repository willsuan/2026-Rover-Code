"""Whole-scene contrasts and diagnostics for the stationary experiments."""

from __future__ import annotations

from collections import Counter
import argparse
from pathlib import Path

import numpy as np

from grasp_revisit.recording import save
from rover_replay.records import canonical
from . import archive, bundles


def estimate(values, *, percent=True):
    """Resample whole, paired scenes. Keep all failed and held scenes."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("expected paired differences")
    if percent:
        x = x * 100.0
    rng = np.random.default_rng(271944)
    boots = []
    for _ in range(16):
        order = rng.integers(len(x), size=(250, len(x)))
        boots.extend(x[order].mean(axis=1))
    return dict(
        mean=float(x.mean()),
        interval95=np.quantile(boots, [0.025, 0.975]).tolist(),
        positive=int((x > 0).sum()),
        negative=int((x < 0).sum()),
    )


def tally(records):
    counts = {k: sum(d[k] for d in records) for k in archive.EVENTS}
    verified = [d for d in records if d["verified"]]
    errors = [d["error_m"] * 1000 for d in verified]
    return dict(
        **counts,
        holds=len(records) - counts["proposed"],
        zero_contact_upper95_per_motion=(
            1.0 - 0.05 ** (1.0 / counts["mechanical"])
            if counts["mechanical"] and not counts["unintended_contact"]
            else None
        ),
        nine=sum(d["frames"] == 9 for d in records),
        motion_stops=sum(d["outcome"] == "motion" for d in records),
        error_p95_mm=float(np.quantile(errors, 0.95)) if verified else None,
        frames_per_camera_mean=float(np.mean([d["frames"] for d in records])),
        failures=dict(
            Counter(
                d.get("reason") or d.get("witness_reason") or d["outcome"]
                for d in records
                if not d["verified"]
            )
        ),
    )


def contrast(rows, target, control):
    def differences(k):
        return [
            int(v[target][k]) - int(v[control][k])
            for r in rows
            for v in [r["outcomes"]]
        ]

    return {
        k: estimate(differences(k)) for k in ("verified", "unintended_contact", "lost")
    }


def summarize(rows):
    names = archive.P.METHODS
    summary = {k: tally([r["outcomes"][k] for r in rows]) for k in names}
    events = {}
    for k in names:
        if k == "baseline":
            continue
        events[k] = []
        for r in rows:
            old = r["outcomes"]["baseline"]
            current = r["outcomes"][k]
            # Record every new and prevented incident rather than just the net.
            for q in ("unintended_contact", "lost"):
                if current[q] != old[q]:
                    touched = current if current[q] else old
                    events[k].append(
                        dict(
                            seed=r["scene"]["seed"],
                            event=q,
                            change="new" if current[q] else "prevented",
                            part=touched.get("obstacle_hit"),
                            stage=r["stage"],
                        )
                    )
    return dict(
        n=len(rows),
        initial_selection=sum(r["initial_selection"] for r in rows),
        stages=dict(Counter(r["stage"] for r in rows)),
        methods=summary,
        guarded_minus_baseline_pp=contrast(rows, "guarded", "baseline"),
        guarded_minus_guided_pp=contrast(rows, "guarded", "guided"),
        stationary_minus_guarded_pp=contrast(rows, "stationary", "guarded"),
        learned_minus_stationary_pp=contrast(rows, "learned", "stationary"),
        changes=events,
    )


def breakdown(rows, field):
    return {
        name: {
            k: tally([r["outcomes"][k] for r in rows if r["scene"][field] == name])
            for k in ("baseline", "guided", "guarded")
        }
        for name in sorted(set(r["scene"][field] for r in rows))
    }


def process(root, b, pilot=False):
    rows, keys = {}, {}
    for part in archive.SIZES:
        rows[part], keys[part] = archive.load(root, part, b, pilot)
    all_rows = [r for part in rows.values() for r in part]
    if len({r["capture"] for r in all_rows}) != len(all_rows):
        raise ValueError("duplicate capture")
    groups = {"small": rows.pop("small0") + rows.pop("small1"), **rows}
    return dict(
        format="stationary-grip-score-v1",
        scope="synthetic",
        pilot=pilot,
        readers=bundles.KEY,
        parts=keys,
        groups={k: summarize(v) for k, v in groups.items()},
        mixed_appearance=breakdown(groups["mixed"], "style"),
        stress_type=breakdown(groups["stress"], "case"),
        solid_type=breakdown(groups["solid"], "case"),
        negative_label=breakdown(groups["negative"], "label"),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    result = process(a.root, bundles.load(), a.pilot)
    key = save(a.output, canonical(result) + b"\n", a.verify)
    for k, v in result["groups"].items():
        print(
            k,
            v["n"],
            {
                q: [d["verified"], d["unintended_contact"], d["lost"]]
                for q, d in v["methods"].items()
            },
        )
    print(key)


if __name__ == "__main__":
    main()
