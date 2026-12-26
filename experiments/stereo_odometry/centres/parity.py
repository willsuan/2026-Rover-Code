"""Measure keypoint locations against a 180 degree rotation without pose data."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from rover_replay.records import canonical, digest, seal
from stereo_quality.data import Images
from ..devon import CAMERA
from ..trails import record, scale, timing

SECTIONS = (22, 8, 21)
RATIOS = (0.5, 0.625, 0.75, 0.875, 1.0)
SAMPLES = 12
BORDER = np.array([CAMERA.width - 1, CAMERA.height - 1], float)


def matches(a, b):
    if min(len(a), len(b)) < 2:
        return {}
    neighbours = cv2.BFMatcher(cv2.NORM_L2).knnMatch(a, b, k=2)
    return {
        m.queryIdx: (m.trainIdx, m.distance)
        for m, n in neighbours
        if m.distance < 0.70 * n.distance
    }


def offsets(p, q, d, e):
    """Ratio in both directions, one descriptor per rounded spatial location."""
    direct = matches(d, e)
    reverse = matches(e, d)
    used_p, used_q = set(), set()
    offsets = []
    for i, (j, _) in sorted(direct.items(), key=lambda pair: pair[1][1]):
        if j not in reverse or reverse[j][0] != i:
            continue
        error = p[i].astype(float) + q[j] - BORDER
        if error @ error > 9:
            continue
        a, b = tuple(np.rint(p[i])), tuple(np.rint(q[j]))
        if a in used_p or b in used_q:
            continue
        offsets.append(error * 0.5)
        used_p.add(a)
        used_q.add(b)
    return np.asarray(offsets, dtype=float).reshape(-1, 2)


def measure(image, extractor):
    """No stereo, no inter-frame matching and no use of the original path."""

    def detect(raw):
        return extractor.extract(Images(CAMERA, raw, raw), 750)

    p, d = detect(image)
    q, e = detect(cv2.rotate(image, cv2.ROTATE_180))
    if len(p) < 2 or len(q) < 2:
        return np.empty((0, 2))
    return offsets(p, q, d, e)


@dataclass(frozen=True)
class Summary:
    ratio: float
    precise: bool
    exposures: int
    measured: int
    features: int
    expected: float
    median: list | None
    p10: list | None
    p90: list | None


def summarize(images, ratio, precise):
    extractor = scale.Extract(scale.Scale(ratio=ratio, accurate=precise))
    residuals = [measure(image, extractor) for image in images]
    values = [np.median(row, axis=0) for row in residuals if len(row) >= 20]

    def score(q):
        return np.percentile(values, q, axis=0).round(6).tolist() if values else None

    return Summary(
        ratio,
        precise,
        len(residuals),
        len(values),
        sum(len(v) for v in residuals if len(v) >= 20),
        0.0 if precise else 0.25 / ratio,
        score(50),
        score(10),
        score(90),
    )


def images(root, section):
    if section not in SECTIONS:
        raise ValueError("development images only")
    route = record.route(section)
    ids = set(
        np.rint(np.linspace(route.first, route.last, SAMPLES)).astype(int).tolist()
    )
    for number, _, pair in route.frames(root):
        if number in ids:
            yield pair.left
            yield pair.right


def run(root, out, *, verify=False, progress=None):
    from dataclasses import asdict

    parallel = timing.preflight()
    cv2.setRNGSeed(86)
    reports = {}
    for section in SECTIONS:
        views = list(images(root, section))
        if len(views) != 2 * SAMPLES:
            raise ValueError("incomplete sample")
        summaries = []
        for precise in (False, True):
            for q in RATIOS:
                value = summarize(views, q, precise)
                if progress:
                    progress(section, value)
                summaries.append(asdict(value))
        reports[str(section)] = dict(
            source=record.route(section).archive, results=summaries
        )
    blob = canonical(
        dict(
            format="detector-rotation-1",
            parallel=parallel,
            numpy=np.__version__,
            driver=digest(Path(__file__).read_bytes()),
            detector=digest(Path(scale.__file__).read_bytes()),
            reports=reports,
        )
    )
    if verify:
        if out.read_bytes() != blob:
            raise ValueError("different location experiment")
    else:
        seal(out, blob)
    return digest(blob)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args()), progress=print))


if __name__ == "__main__":
    main()
