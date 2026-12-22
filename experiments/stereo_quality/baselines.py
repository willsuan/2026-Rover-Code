"""Compare conventional stereo variants only on development scenes."""

from __future__ import annotations
import argparse
from pathlib import Path
import json
from collections import defaultdict

import cv2 as cv
import numpy as np

from .archives import FIT, TUNE, sha
from .data import read
from .matcher import MODES, prepare, match


def measure(pred, ref):
    """Coverage, yield and conditional error have different denominators."""
    delta = np.abs(pred.disparity - ref.disparity)
    result = {}
    for group, mask in [("visible", ref.visible), ("all", ref.evaluable)]:
        total = int(mask.sum())
        if not total:
            raise ValueError("empty_truth")
        stats = {}
        for key, present in [
            ("raw", pred.valid),
            ("consistency", pred.valid & (pred.error <= 1.0)),
        ]:
            accepted = present & mask
            count = int(accepted.sum())
            good = int(np.count_nonzero(accepted & (delta <= 1.0)))
            stats[key] = dict(
                labeled=total,
                accepted=count,
                correct=good,
                coverage=count / total,
                correct_fraction=good / total,
                bad_px=1.0 - good / count if count else None,
            )
        result[group] = stats
    return result


def run(root):
    cv.setNumThreads(1)
    rows = []
    groups = defaultdict(list)
    for part, names in (("fit", FIT), ("tune", TUNE)):
        for name in names:
            images, ref = read(root, name)
            for mode in MODES:
                views = prepare(images, mode)
                for method in ("bm", "three"):
                    data = measure(match(views, method), ref)
                    rows.append(
                        dict(
                            split=part,
                            scene=name,
                            normalization=mode,
                            matcher=method,
                            **data,
                        )
                    )
                    groups[(part, method, mode)].append(data["visible"]["consistency"])
            print(part, name, flush=True)
    summary = []
    for (part, method, mode), items in groups.items():
        metrics = {
            key: float(np.mean([x[key] for x in items]))
            if all(x[key] is not None for x in items)
            else None
            for key in ("coverage", "correct_fraction", "bad_px")
        }
        summary.append(
            dict(
                split=part,
                matcher=method,
                normalization=mode,
                pairs=len(items),
                **metrics,
            )
        )
    return dict(
        scope="stereo-dev-normalization",
        manifest=sha(root / "manifest.json"),
        opencv=cv.__version__,
        numpy=np.__version__,
        visible_consistency=summary,
        rows=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    report = run(a.source)
    with a.output.open("x") as f:
        json.dump(report, f, allow_nan=False, sort_keys=True, separators=(",", ":"))
        f.write("\n")
