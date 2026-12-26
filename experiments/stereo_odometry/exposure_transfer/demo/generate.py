"""Calibrated synthetic stereo pairs, actual camera matches and a known dolly."""

from __future__ import annotations

import argparse
from base64 import b64encode
from dataclasses import asdict, dataclass, replace
from itertools import islice
from pathlib import Path

import cv2
import numpy as np

from rover_replay.records import canonical, digest, seal
from stereo_mapping import boulders, quarry
from stereo_quality.data import Images
from study_io import opencv

from ... import descriptors, motion, pipeline, refine, sparse
from ...devon import CAMERA
from ...trails import record, scale, timing
from ...window import bundle, capture, fast, landmarks, native, stream, tracker
from .. import faults, reader

FORMAT = "quarry-radiometry-1"
VIEWS = (*faults.VIEWS, "outages")
SEED = quarry.DEMO
START = 14
COUNT = 43
STEP_US = 200_000
BLANK = (11, 12, 13)
MISSING = (26, 27, 28)
JPEG_QUALITY = 91


def implementation():
    import _stereo_patch
    import _stereo_window

    modules = (
        boulders,
        quarry,
        reader,
        reader.optics,
        faults,
        descriptors,
        motion,
        pipeline,
        refine,
        sparse,
        record,
        scale,
        timing,
        bundle,
        capture,
        fast,
        landmarks,
        native,
        stream,
        tracker,
        opencv,
        _stereo_patch,
        _stereo_window,
    )
    return {m.__name__: digest(Path(m.__file__).read_bytes()) for m in modules} | {
        "generator": digest(Path(__file__).read_bytes())
    }


def render():
    """Generate this calibration at the ray origin. Never relabel a different rig."""
    pairs, truth = [], []
    for i, (position, stamp, pair, ref) in enumerate(
        islice(quarry.frames(SEED, 84, camera=CAMERA), START, START + COUNT)
    ):
        if (
            position != START + i
            or stamp != position * STEP_US
            or pair.camera != CAMERA
        ):
            raise ValueError("changed simulation calibration or clock")
        pairs.append(pair)
        truth.append((ref.pose, ref.left_d))
    if len(pairs) != COUNT:
        raise ValueError("incomplete simulated course")
    return pairs, truth


def lighting(pair, i, view):
    if view == "original":
        return pair
    if view == "outages":
        if i in BLANK:
            return replace(pair, right=np.full_like(pair.right, 255))
        if i in MISSING:
            return None
        return pair
    if view not in faults.PERIOD:
        raise ValueError("unknown light")
    n = faults.PERIOD[view]
    cycle, slot = divmod(i, n)
    settings = faults.parameters(view, SEED, cycle)
    return Images(
        CAMERA,
        *(
            faults.expose(raw, eye, settings, (slot + 0.5) / n, view)
            for eye, raw in enumerate((pair.left, pair.right))
        ),
    )


def support(result):
    """Recover the exact mask counted by motion.screen on the measured pair pose."""
    if not result.accepted:
        return np.empty((0, 3))
    pair = result.pair
    tracks = pair.tracks
    xyz = motion.apply(motion.invert(pair.pose), motion.points(CAMERA, tracks))
    with np.errstate(divide="ignore", invalid="ignore"):
        pixel = np.linalg.norm(motion.project(CAMERA, xyz) - tracks.next_left, axis=1)
        predicted = CAMERA.f_px * CAMERA.baseline_m / xyz[:, 2] - CAMERA.offset_px
    keep = (
        (xyz[:, 2] > 0.25)
        & (pixel < 2)
        & (np.abs(predicted - tracks.next_disparity) <= 1.2)
    )
    if int(keep.sum()) != pair.status["stereo_inliers"]:
        raise ValueError("display and estimator disagree on stereo support")
    return np.column_stack((tracks.next_left[keep], tracks.next_disparity[keep]))


@dataclass(frozen=True)
class Result:
    state: str
    row: dict
    marks: np.ndarray
    images: list[int] | None


def estimate(inputs, mode, stills):
    """No light identity, pristine copy, simulator pose or depth is available here."""
    cv2.setRNGSeed(86)
    camera = reader.Reader(mode)
    measurements = []
    for i, pair in enumerate(inputs):
        if pair is not None:
            pair = replace(pair, left=pair.left.view(), right=pair.right.view())
            pair.left.flags.writeable = False
            pair.right.flags.writeable = False
        a, b = camera.trails.attempts, camera.trails.substitutions
        stamp = (i + 1) * STEP_US
        result, state = camera.update(i, stamp * 1000, pair)
        row = record.observation(
            i,
            stamp,
            result,
            camera.trails.attempts - a,
            camera.trails.substitutions - b,
        )
        # This immutable copy is exactly what the detector saw. A missing
        # or unusable pair clears it. Never write into the camera history.
        displayed = stills.pair(camera.trails._last)
        measurements.append(Result(state, row, support(result), displayed))
    return measurements


class Stills:
    """Only display copies are JPEG compressed. Dedupe by full uncompressed pixels."""

    def __init__(self):
        self.lookup = {}
        self.pictures = []

    def store(self, raw):
        if raw.dtype != np.uint8 or raw.shape != CAMERA.shape:
            raise ValueError("wrong display pixels")
        key = digest(raw.tobytes())
        if key not in self.lookup:
            ok, data = cv2.imencode(
                ".jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
            )
            if not ok:
                raise ValueError("display encoding failed")
            self.lookup[key] = len(self.pictures)
            self.pictures.append(
                "data:image/jpeg;base64," + b64encode(data.tobytes()).decode("ascii")
            )
        return self.lookup[key]

    def pair(self, pair):
        return None if pair is None else [self.store(pair.left), self.store(pair.right)]


def marks(points, reference):
    """The fourth field is for retrospective inspection only, nearest left pixel."""
    x, y, d = points.T
    if len(points) and not (
        np.isfinite(points).all()
        and (d > 0).all()
        and (x - d >= 0).all()
        and (x < CAMERA.width - 0.5).all()
        and (y >= 0).all()
        and (y < CAMERA.height - 0.5).all()
    ):
        raise ValueError("invalid stereo mark")
    exact = reference[np.rint(y).astype(int), np.rint(x).astype(int)]
    if not np.isfinite(exact).all() or (exact < 0).any():
        raise ValueError("invalid rendered disparity")
    return np.rint(1000 * np.column_stack((points, exact))).astype(int).tolist()


def translation_error(previous, current, measured):
    relative = motion.invert(previous) @ current
    return float(np.linalg.norm(relative[:3, 3] - np.asarray(measured)[:3, 3]) * 1000)


def totals(samples):
    errors = [s["error_mm"] for s in samples if s["accepted"]]
    return dict(
        accepted=len(errors),
        intervals=len(samples) - 1,
        median_mm=round(float(np.median(errors)), 3) if errors else None,
        p95_mm=round(float(np.percentile(errors, 95)), 3) if errors else None,
        worst_mm=max(errors) if errors else None,
    )


def describe(mode, inputs, values, truth, stills):
    """Do all comparisons after the corresponding camera histories are complete."""
    formatter = reader.Conditioner(mode)
    samples = []
    for i, (pair, value) in enumerate(zip(inputs, values, strict=True)):
        conditioned, state = formatter.prepare(pair)
        row = value.row
        if (
            state != value.state
            or row["supported"] != len(value.marks)
            or stills.pair(conditioned) != value.images
        ):
            raise ValueError("different display treatment")
        error = None
        if row["accepted"]:
            if not i:
                raise ValueError("launch has no previous frame")
            error = translation_error(truth[i - 1][0], truth[i][0], row["transform"])
        samples.append(
            dict(
                state=state,
                images=value.images,
                accepted=row["accepted"],
                reason=row["reason"],
                tracks=row["tracks"],
                matches=marks(value.marks, truth[i][1]),
                error_mm=round(error, 4) if error is not None else None,
            )
        )
    return dict(
        **totals(samples),
        digest=digest(canonical([v.row for v in values])),
        samples=samples,
    )


def diagnostics(pair):
    if pair is None:
        return None
    metrics = [reader.inspect(a) for a in (pair.left, pair.right)]
    return [
        dict(
            mean=round(eye.mean, 3),
            clip=round(eye.clipped, 6),
            sd=round(eye.deviation, 3),
        )
        for eye in metrics
    ]


def focus(view, lenses):
    """Fix a starting exposure by camera evidence alone. Never pick the best estimator."""
    if view == "outages":
        return BLANK[1]
    if view == "original":
        return len(lenses) // 2
    if view == "glare":
        return int(np.argmax([max(eye["clip"] for eye in pair) for pair in lenses]))
    if view == "asymmetric":
        return int(np.argmax([abs(a["mean"] - b["mean"]) for a, b in lenses]))
    if view == "veil":
        return int(np.argmin([min(eye["sd"] for eye in pair) for pair in lenses]))
    raise ValueError("unknown selection")


def build(progress=None):
    parallel = timing.preflight()
    originals, truth = render()
    stills = Stills()
    groups = {}
    for view in VIEWS:
        inputs = [lighting(pair, i, view) for i, pair in enumerate(originals)]
        observed = [diagnostics(v) for v in inputs]
        outputs = {mode: estimate(inputs, mode, stills) for mode in reader.METHODS}
        methods = {
            mode: describe(mode, inputs, seq, truth, stills)
            for mode, seq in outputs.items()
        }
        groups[view] = dict(
            focus=focus(view, observed),
            received=[stills.pair(pair) for pair in inputs],
            lenses=observed,
            methods=methods,
        )
        if progress:
            progress(view, {name: m["accepted"] for name, m in methods.items()})
    return dict(
        format=FORMAT,
        scope="synthetic",
        seed=SEED,
        start=START,
        count=COUNT,
        step_us=STEP_US,
        camera=asdict(CAMERA),
        source=implementation(),
        parallel=parallel,
        numpy=np.__version__,
        quality=JPEG_QUALITY,
        groups=groups,
        pictures=stills.pictures,
        pixel_hashes=list(stills.lookup),
    )


def manifest(doc, key):
    groups = {}
    for view, panel in doc["groups"].items():
        methods = {}
        for name, result in panel["methods"].items():
            samples = result["samples"]
            methods[name] = {k: v for k, v in result.items() if k != "samples"} | dict(
                rejected=[i for i, x in enumerate(samples) if i and not x["accepted"]],
                changed=sum(
                    t["state"] not in ("original", "absent", "unusable")
                    for t in samples
                ),
            )
        groups[view] = dict(focus=panel["focus"], methods=methods)
    return dict(
        format=FORMAT,
        scope="synthetic",
        payload=key,
        groups=groups,
        camera=doc["camera"],
        exposures=doc["count"],
        stills=len(doc["pictures"]),
    )


def save(path, data, verify=False):
    if verify:
        if path.read_bytes() != data:
            raise ValueError("different synthetic data in " + path.name)
    else:
        seal(path, data)
    return digest(data)


def run(folder, *, verify=False, progress=None):
    data = build(progress)
    key = save(folder / "scene.json", canonical(data), verify)
    return save(folder / "manifest.json", canonical(manifest(data, key)), verify)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(run(**vars(args), progress=lambda name, ok: print(name, ok, flush=True)))


if __name__ == "__main__":
    main()
