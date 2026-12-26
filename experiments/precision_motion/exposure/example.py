"""Export one matched synthetic replay for inspection, including missing-image masks."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np
from keyframe_motion import cohort
from study_io import opencv

from . import optics, replay, scenes, score, tracker


def images(sample):
    """Scheduled slots only. A zero-filled image without its mask is meaningless."""
    packed = np.zeros((3, scenes.STEPS // 2 + 1, 2, scenes.H, scenes.W), "u1")
    valid = np.zeros(packed.shape[:2], bool)
    for i, pair in enumerate(sample.frames[::2]):
        prepared, evidence = optics.prepare(2 * i, pair)
        for j, p in enumerate((pair, optics.search(prepared, evidence), prepared)):
            if p is not None:
                valid[j, i] = True
                packed[j, i] = (p.left, p.right)
    return dict(
        received=packed[0],
        processed=packed[1],
        direct=packed[2],
        present=valid[0],
        usable=valid[1],
    )


def export(root, part, index, view, out, *, verify=False):
    if part not in scenes.TEST or view not in scenes.VIEWS:
        raise ValueError("select a held exposure example")
    opencv.serial()
    collection, items = replay.store(root, part)
    row, x = next(collection.read(index=index))
    meta, clean, truth = scenes.acquire(items[index])
    if any(row[k] != v for k, v in meta.items()) or not np.array_equal(
        x["truth"], truth
    ):
        raise ValueError("different motion for display")
    sample = scenes.intervene(clean, view, row["seed"], row["draw"])
    if scenes.stamp(sample.frames) != row["views"][view]:
        raise ValueError("different display exposures")
    cal = score.calibrate(score.read(root, "cal"))
    cohort.store(root / "calibration.json", cal, True)
    j = scenes.VIEWS.index(view)
    b = io.BytesIO()
    np.savez_compressed(
        b,
        format="exposure-inspection-1",
        scope="synthetic",
        part=part,
        index=index,
        group=row["group"],
        view=view,
        physics=row["physics"],
        methods=replay.METHODS,
        seconds=np.arange(scenes.STEPS + 1) * 0.1,
        truth=x["truth"],
        poses=x["poses"][j],
        state=x["state"][j],
        states=[s.name.lower() for s in optics.State],
        quality=x["quality"][j],
        quality_fields=["clipped", "extreme"],
        reason=x["reason"][j],
        closure_m=x["closure_m"][j],
        veto_m=tracker.MAX_CLOSURE_M,
        reasons=replay.REASONS,
        diagnostics=replay.UNCERTAINTY,
        scale_m=x["scale"][j],
        adaptive_radius_m=x["scale"][j, -1] * cal["multiplier"],
        **images(sample),
    )
    return cohort.save(out, b.getvalue(), verify)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("part", choices=scenes.TEST)
    p.add_argument("index", type=int)
    p.add_argument("view", choices=scenes.VIEWS)
    p.add_argument("out", type=Path)
    p.add_argument("--verify", action="store_true")
    print(export(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
