"""Recheck every decision with projected geometry and pair with audited controls."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from camera_tracking import score as tracking
from corridor_study.choice import Settings
from rover_dynamics.scores import distribution, paired
from rover_replay.records import canonical, digest, parse, seal
from single_survey import impact, link_gap
from . import projected, drive as D, audit, score

CONTROLS = ("prior", "spectral", "guarded", "selected")
CANDIDATE = "projected"
ARMS = (*CONTROLS, CANDIDATE)
FLAGS = ("success", "declined", "strike", "unsettled")


def summarize(raw):
    counts = {}
    groups = {}
    for name in ARMS:
        rows = raw[name]
        values = {k: np.array([v[k] for v in rows]) for k in (*FLAGS, "end_m")}
        if name != "prior" and not np.array_equal(
            values["declined"], groups["prior"]["declined"]
        ):
            raise ValueError("declines differ")
        groups[name] = values
        active = values["end_m"][~values["declined"]]
        counts[name] = dict(
            n=len(rows),
            **{k: int(values[k].sum()) for k in FLAGS},
            after_start_m=distribution(active) if active.size else None,
        )
    candidate = groups[CANDIDATE]
    diffs = {}
    for name in CONTROLS:
        ref = groups[name]
        diffs[name] = dict(
            **paired(candidate, ref),
            events={k: tracking.counts(candidate[k], ref[k]) for k in FLAGS},
        )
    return dict(counts=counts, differences=diffs)


def source_score(path, suite):
    blob = path.read_bytes()
    base = parse(blob)
    if (
        base["format"] != "camera-recovery-drives-1"
        or base["scope"] != "synthetic"
        or base["pilot"] is not suite.survey.pilot
        or base["selection"] != suite.survey.key
        or base["prior"] != suite.survey.prior_key
        or base["reader"] != suite.reader.key
        or base["scoring"] != digest(Path(score.__file__).read_bytes())
        or any(
            base["code"][m.__name__] != digest(Path(m.__file__).read_bytes())
            for m in (audit, D, tracking, score.action_check, impact, link_gap)
        )
    ):
        raise ValueError("different controller comparison")
    return base["parts"], digest(blob)


def analyze(root, part, suite, native, evidence):
    extra = projected.store(root, part, suite, native)
    controls = {arm: D.store(root, part, arm, suite, native) for arm in CONTROLS}
    sources = {k: repo.inventory()[1] for k, repo in controls.items()}
    if any(value != evidence["sources"][name] for name, value in sources.items()):
        raise ValueError("different control recordings")
    raw = {name: [] for name in ARMS}
    contacts = []
    fixes = []
    decisions = 0
    origins = {}
    cfg = Settings(**extra.recipe["settings"])
    for arm, repo in {**controls, CANDIDATE: extra}.items():
        for row, values in repo.read():
            i = row["index"]
            x = {k: v[0] for k, v in values.items()}
            if arm == CANDIDATE:
                result, fix, start, steps = audit.check(repo.recipe, row, x, suite)
                fixes.append(fix)
                decisions += steps
                if result["strike"]:
                    hit = impact.inspect(repo.recipe, row, x)
                    if hit["proxy"]["category"] != "other":
                        hit["shaft"] = link_gap.compare(repo.recipe, hit, x)
                    contacts.append(hit)
            else:
                result, _, start = tracking.arrival(repo.recipe, D.METHOD, row, x, cfg)
            key = score.checkpoints(row, x, start)
            if origins.setdefault(i, key) != key:
                raise ValueError("different motion before return")
            raw[arm].append(result)
    summary = summarize(raw)
    for arm in CONTROLS:
        if any(
            summary["counts"][arm][k] != evidence["arms"][arm][k] for k in (*FLAGS, "n")
        ):
            raise ValueError("different control outcomes")
    return (
        raw,
        fixes,
        dict(
            **summary,
            sources=dict(sources, projected=extra.inventory()[1]),
            decisions=decisions,
            contacts=contacts,
            correction=score.corrected_values(fixes),
        ),
    )


def run(
    folder,
    previous,
    weights,
    root,
    baseline,
    out,
    *,
    pilot=False,
    portable=False,
    verify=False,
    progress=None,
):
    suite = D.Setup.open(folder, previous, weights, pilot)
    evidence, key = source_score(baseline, suite)
    primary = {k: [] for k in ARMS}
    fixes = []
    parts = {}
    for part in projected.PARTS:
        raw, extra, parts[part] = analyze(
            root, part, suite, not portable, evidence[part]
        )
        if part in ("combined", "repeat"):
            fixes.extend(extra)
            for arm in ARMS:
                primary[arm].extend(raw[arm])
        if progress:
            progress(
                str(
                    (
                        part,
                        parts[part]["decisions"],
                        parts[part]["counts"][CANDIDATE]["success"],
                    )
                )
            )
    result = dict(
        format="projected-control-1",
        scope="synthetic",
        pilot=pilot,
        baseline=key,
        primary=dict(**summarize(primary), correction=score.corrected_values(fixes)),
        parts=parts,
        code=digest(Path(__file__).read_bytes()),
    )
    blob = canonical(result) + b"\n"
    if verify:
        if out.read_bytes() != blob:
            raise ValueError("different geometric-control score")
    else:
        seal(out, blob)
    return digest(blob)


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(30)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "previous", "weights", "root", "baseline", "out"):
        p.add_argument(name, type=Path)
    for name in ("pilot", "portable", "verify"):
        p.add_argument("--" + name, action="store_true")
    print(run(**vars(p.parse_args()), progress=lambda x: print(x, flush=True)))


if __name__ == "__main__":
    main()
