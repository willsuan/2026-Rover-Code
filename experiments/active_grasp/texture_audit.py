"""Audit one detector under a color change with grip, geometry and range fixed.

No new arm motion is scored. Contact and loss annotations always refer to
the already recorded, unchanged source proposal.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import cv2 as cv
from grasp_revisit import recording as R
from near_surface import archive as earlier
from rover_replay.records import canonical
from . import bundles, calibrate, confirm, confirmation_trial as trial, demo, policy


def eligible(row):
    d = row["outcomes"]["guarded"]
    return d["proposed"] and d["frames"] == 9


def retained(row, cut, pattern):
    score = row["pattern"] if pattern else row["scores"]["guarded"]
    return score is not None and score["corroborated"] <= cut["corroborated"]


def summarize(rows, cut):
    cases = [r for r in rows if eligible(r)]

    def tally(items):
        observed = [r["outcomes"]["guarded"] for r in items]
        return dict(
            count=len(observed),
            **{
                k: sum(v[k] for v in observed)
                for k in ("verified", "unintended_contact", "lost")
            },
        )

    active = [r for r in cases if retained(r, cut, False)]
    perturbed = [r for r in cases if retained(r, cut, True)]
    if any(
        retained(r, cut, False) != r["outcomes"]["corroborated"]["proposed"]
        for r in cases
    ):
        raise ValueError("different unaltered veto")
    return dict(eligible=tally(cases), original=tally(active), pattern=tally(perturbed))


def example(folder, part, row, b, cut, verify):
    scene = trial.fixture(part, row["index"])
    spec, rgb, z = calibrate.unpack(scene)
    d = policy.inspect(
        spec, rgb, z, b.readers, b.model, b.limits, only="guarded"
    ).decisions["guarded"]
    if not eligible(row) or d.frames != 9 or not d.proposed:
        raise ValueError("missing nine-frame proposal")
    pair = R.prepare(spec, rgb, z).final
    results = {}
    for color in ("original", "pattern"):
        images = rgb if color == "original" else earlier.pattern(rgb, scene.seed)
        fixed = tuple(
            replace(v, image=replace(v.image, rgb=images[v.index, -1])) for v in pair
        )
        score = confirm.measure(fixed, images, z, {"source": d})["source"]
        expected = row["scores"]["guarded"] if color == "original" else row["pattern"]
        if score != expected:
            raise ValueError("different response after replay")
        files = {}
        for v in fixed:
            name = f"{color}-cam{v.index}.png"
            valid, png = cv.imencode(".png", v.image.rgb[..., ::-1])
            if not valid:
                raise ValueError("encoding failed")
            files[name] = R.save(folder / name, png.tobytes(), verify)
        results[color] = dict(
            sha256=files,
            score=score,
            retained=retained(row, cut, color == "pattern"),
            strip=demo.color_strip(fixed, images, z, d, cut, score),
        )
    return dict(
        scene=row["scene"],
        preview=f"checked-{part}-{row['index']}",
        original_transfer=row["outcomes"]["guarded"]["transfer"],
        views=results,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("thresholds", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    b = bundles.load()
    cut, key = confirm.limits(a.thresholds)
    groups = {}
    receipts = {}
    issue = None
    for part in trial.SIZES:
        rows, receipts[part] = trial.load(a.archive, part, key, cut)
        groups[part] = summarize(rows, cut)
        for row in rows:
            if issue is None and (
                eligible(row)
                and row["outcomes"]["guarded"]["unintended_contact"]
                and not retained(row, cut, False)
                and retained(row, cut, True)
            ):
                issue = example(a.output, part, row, b, cut, a.verify)
    doc = dict(
        format="frozen-pad-appearance-v1",
        scope="synthetic-detector-only",
        approval=False,
        threshold=key,
        parts=receipts,
        original_motion_annotations=groups,
        example=issue,
    )
    print(R.save(a.output / "audit.json", canonical(doc) + b"\n", a.verify), groups)


if __name__ == "__main__":
    main()
