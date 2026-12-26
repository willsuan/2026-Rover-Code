"""Review a receiving window with optional scalar-renderer calibration."""

from __future__ import annotations
import argparse
from pathlib import Path

import cv2 as cv
from optical_release import reader as R
from release_mixture import reader as M
from rover_replay.records import canonical, digest, parse
from . import fit

PROFILE = "c59f67e1091dfdf3fe5cc7535c9a0f0a85ea42b8bc6591dedc7715c39759f426"


def issued():
    raw = Path(__file__).with_name("scalar.json").read_bytes()
    data = parse(raw)
    if (
        digest(raw) != PROFILE
        or data["pilot"] is not False
        or data["fit"] != digest(Path(fit.__file__).read_bytes())
    ):
        raise ValueError("unexpected scalar calibration")
    return fit.model(data)


def review(folder, marker, *, scalar=False):
    receipt, spec, depth = R.load(folder)
    # Legacy depth captures carry source identity but no ray engine identity.
    # Never infer the rendering method from an image or from its filename.
    enabled = scalar and spec["source"] == "synthetic"
    limits, distribution = issued() if enabled else (None, None)
    return dict(
        format="receiving-scalar-review-v1",
        scope="offline-diagnostic",
        approval=False,
        source=spec["source"],
        capture=receipt,
        calibration=PROFILE if enabled else None,
        **M.inspect(spec["cameras"], depth, spec["jaw"], marker, limits, distribution),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--marker-mm", type=float, nargs=2, required=True, metavar=("X", "Y")
    )
    p.add_argument(
        "--scalar",
        action="store_true",
        help="use only with synthetic windows from the scalar renderer",
    )
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    result = review(a.capture, a.marker_mm, scalar=a.scalar)
    print(
        result["optical"]["optical_interval"],
        result["empirical"],
        R.save(a.output, canonical(result) + b"\n", a.verify),
    )


if __name__ == "__main__":
    main()
