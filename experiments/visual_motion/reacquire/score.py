"""Matched course outcomes, delayed fixes and first-link contact review."""

from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
import cv2
import numpy as np

from camera_tracking import score as tracking, audit as action_check
from rover_dynamics.scores import paired, distribution
from rover_replay.records import canonical, digest, seal
from single_survey import impact, link_gap
from visual_motion import scene

from . import drive as D, audit


def checkpoints(row, x, start):
    """All alternatives share observations until the receiver can affect action."""
    event = row["event"]
    fields = [
        x[k]
        for k in (
            "endpoints",
            "origin",
            "pair",
            "intended",
            "raised",
            "support",
            "up",
            "disparity",
        )
    ]
    if not event:
        return start, scene.identify([x[k] for k in sorted(x)]), row["views"]
    j = event["received"]
    k = 5 * j
    count = j // D.S.route.INTERVALS
    return (
        start,
        scene.identify(
            [
                *fields,
                x["commands"][:k],
                x["gyro"][: k + 1],
                x["poses"][: k + 1],
                x["peak"][:k],
                x["feedback"][:count],
                x["applied"][:count],
                x["images"][:j],
                x["quality"][:j],
                x["motion"][:j],
            ]
        ),
    )


def corrected_values(rows):
    active = [x for x in rows if x is not None]
    if not active:
        return dict(n=0)
    source = np.array([z["prior_m"] for z in active])
    target = np.array([z["corrected_m"] for z in active])
    return dict(
        n=len(active),
        used=sum(z["used"] for z in active),
        shifted=sum(z["applied"] for z in active),
        projection=dict(Counter(z["projection"] for z in active)),
        refused=dict(Counter(z["reason"] for z in active if z["reason"])),
        prior_m=distribution(source),
        after_m=distribution(target),
        improved=int((target < source).sum()),
        worsened=int((target > source).sum()),
        new_over80=int(((target > 0.08) & (source <= 0.08)).sum()),
        removed_over80=int(((target <= 0.08) & (source > 0.08)).sum()),
    )


def summarize(raw):
    groups = {}
    counts = {}
    baseline = None
    for arm in D.ARMS:
        rows = raw[arm]
        values = {k: np.array([v[k] for v, _ in rows]) for k in rows[0][0]}
        active = ~values["declined"]
        if baseline is None:
            baseline = active
        if not np.array_equal(active, baseline):
            raise ValueError("departures differ")
        numbers = {
            k: int(values[k].sum())
            for k in ("success", "strike", "unsettled", "declined", "rerouted")
        }
        counts[arm] = dict(
            n=len(rows),
            **numbers,
            strikes=np.flatnonzero(values["strike"]).tolist(),
            after_start={
                k: distribution(values[k][active])
                for k in ("end_m", "tracking_m", "variation_mps", "peak_tilt_rad")
            }
            if active.any()
            else {},
            correction=corrected_values([diag for _, diag in rows]),
        )
        groups[arm] = {
            k: values[k]
            for k in (
                "success",
                "strike",
                "unsettled",
                "end_m",
                "tracking_m",
                "variation_mps",
            )
        }

    differences = {}
    for a, b in (
        ("selected", "prior"),
        ("spectral", "prior"),
        ("guarded", "prior"),
        ("late", "prior"),
        ("selected", "guarded"),
        ("selected", "spectral"),
        ("late", "selected"),
    ):
        x, y = groups[a], groups[b]
        differences[a + "_vs_" + b] = dict(
            **paired(x, y),
            events={
                k: tracking.counts(x[k], y[k])
                for k in ("success", "strike", "unsettled")
            },
        )
    return dict(arms=counts, differences=differences)


def analyze(root, part, suite, native, progress):
    raw = {}
    shared = {}
    fixes = {}
    sources = {}
    contacts = {}
    checks = {}
    for arm in D.ARMS:
        repo = D.store(root, part, arm, suite, native)
        sources[arm] = repo.inventory()[1]
        raw[arm] = []
        contacts[arm] = []
        checks[arm] = 0
        for row, data in repo.read():
            i = row["index"]
            x = {k: v[0] for k, v in data.items()}
            values, diag, start, n = audit.check(repo.recipe, row, x, suite)
            checks[arm] += n
            key = checkpoints(row, x, start)
            if shared.setdefault(i, key) != key:
                raise ValueError("different measurements before return")
            if arm in ("selected", "late") and row["event"] is not None:
                event = dict(row["event"])
                event.pop("release")
                if fixes.setdefault(i, event) != event:
                    raise ValueError(
                        "late correction differs from immediate correction"
                    )
            if values["strike"]:
                hit = impact.inspect(repo.recipe, row, x)
                if hit["proxy"]["category"] != "other":
                    hit["shaft"] = link_gap.compare(repo.recipe, hit, x)
                contacts[arm].append(hit)
            raw[arm].append((values, diag))
        if progress:
            progress(
                str(
                    (
                        part,
                        arm,
                        checks[arm],
                        sum(v["success"] for v, _ in raw[arm]),
                        len(contacts[arm]),
                    )
                )
            )
    return raw, dict(
        **summarize(raw), contacts=contacts, decisions=checks, sources=sources
    )


def run(
    folder,
    previous,
    weights,
    root,
    out,
    *,
    portable=False,
    pilot=False,
    verify=False,
    progress=None,
):
    suite = D.Setup.open(folder, previous, weights, pilot)
    parts = {}
    primary = {k: [] for k in D.ARMS}
    for part in D.PARTS:
        raw, parts[part] = analyze(root, part, suite, not portable, progress)
        if part in ("combined", "repeat"):
            for arm in primary:
                primary[arm].extend(raw[arm])
    modules = (D, audit, tracking, action_check, impact, link_gap)
    result = dict(
        format="camera-recovery-drives-1",
        scope="synthetic",
        pilot=pilot,
        selection=suite.survey.key,
        prior=suite.survey.prior_key,
        reader=suite.reader.key,
        selected=suite.reader.method,
        primary=summarize(primary),
        parts=parts,
        scoring=digest(Path(__file__).read_bytes()),
        code={k.__name__: digest(Path(k.__file__).read_bytes()) for k in modules},
    )
    raw = canonical(result) + b"\n"
    if verify:
        if out.read_bytes() != raw:
            raise ValueError("different recovery drive score")
    else:
        seal(out, raw)
    return digest(raw)


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(30)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "previous", "weights", "root", "out"):
        p.add_argument(name, type=Path)
    for flag in ("pilot", "verify", "portable"):
        p.add_argument("--" + flag, action="store_true")
    print(run(**vars(p.parse_args()), progress=lambda x: print(x, flush=True)))


if __name__ == "__main__":
    main()
