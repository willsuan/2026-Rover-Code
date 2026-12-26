"""Compare pre-grip camera proposals and optionally read a bound terminal observation."""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2 as cv

from optical_release.reader import save
from pair_runtime.search import Burst
from pose_runtime.rotation import Bank
from rover_replay.records import canonical, digest
from static_witness import reader as Y
from surface_runtime import reader as S, depth as D

from .planner import W, plan


MODEL = Path(Y.__file__).with_name("model.json")


def assess(earlier, source, window, feedback, models, bank):
    # Construct fresh per-burst score tables only. Geometry may be reused.
    return S.assess(earlier, source, window, feedback, models, Burst(bank))


def review(before, marker, *, after=None, maps=False, prepare=False):
    identity, spec = Y.metadata(before / "capture.json")
    rgb, z = W.pair_review.read_arrays(
        before / "frames.npz", spec["sha256"], extended=True
    )
    readers = W.E.Readers.load()
    decision = plan((spec, rgb, z), readers, marker).record()
    observed = None
    if after is not None:
        binding, prior, earlier, window, feedback = S.load(before, after, marker)
        if prior != identity:
            raise ValueError("terminal packet belongs to a different source")
        models, receipt = Y.load_model(MODEL, False)
        answer = assess(
            D.Source.prepare(earlier, prior) if prepare else earlier,
            prior,
            window,
            feedback,
            models,
            Bank.build(cache=maps),
        )
        observed = dict(
            binding=binding,
            model_sha256=receipt,
            result=answer,
            executed_action_verified=False,
        )
    return dict(
        format="arm-pipeline-review-v1",
        scope="offline-diagnostic",
        approval=False,
        source=spec["source"],
        calibration=readers.key,
        release_profile=W.E.PROFILE,
        before_sha256=identity,
        free_heading_required=["turn", "combined"],
        planning=decision,
        planning_sha256=digest(canonical(decision)),
        observation=observed,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("before", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--after", type=Path)
    p.add_argument(
        "--marker-mm", type=float, nargs=2, required=True, metavar=("X", "Y")
    )
    p.add_argument("--maps", action="store_true")
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    result = review(
        a.before, a.marker_mm, after=a.after, maps=a.maps, prepare=a.prepare
    )
    print(
        result["planning"]["choices"],
        save(a.output, canonical(result) + b"\n", a.verify),
    )


if __name__ == "__main__":
    main()
