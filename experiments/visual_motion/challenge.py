"""Preserve the camera evidence behind every overconfident stripe miss."""

from __future__ import annotations
import argparse
from dataclasses import asdict
from pathlib import Path
import io

import cv2
import numpy as np
from rover_replay.records import digest, canonical, seal, parse
from rover_dynamics.observations import relative
from . import (
    archive as A,
    cohort as T,
    evaluate as D,
    fusion as F,
    online as O,
    profile as P,
    scene as S,
)

SCORE = "47fa1eafd7733efe5b8373ec05a485aaf2bc4cf77a7d4290597e9730ae7e4496"
LIMIT = 0.08
PARTS = ("bands", "compound")
MANIFEST = Path(__file__).with_name("stripe-cases.json")


def pick(error, radius):
    if (
        error.ndim != 1
        or error.shape != radius.shape
        or not len(error)
        or not np.isfinite([error, radius]).all()
        or np.min(error) < 0
        or np.min(radius) <= 0
    ):
        raise ValueError("invalid endpoint or radius")
    return np.flatnonzero((error > LIMIT) & (radius <= LIMIT)).tolist()


def extract(archive, prior, models, result):
    if digest(result) != SCORE:
        raise ValueError("different test results")
    score = parse(result)
    suite = D.Suite.load(prior, models, T.sources(archive))
    if suite.keys != score["models"] or P.load()[0].key != suite.keys[F.PRIMARY]:
        raise ValueError("different camera model")
    panels = [T.load(archive, (name,)) for name in PARTS]
    A.paired(*(p.as_archive() for p in reversed(panels)))
    values = {}
    for name, panel in zip(PARTS, panels, strict=True):
        record, stats = D.summarize(panel, "none", suite)
        record["calibration"] = D.coverage(score["calibration"]["none"], stats)
        if (
            panel.identities[name] != score["inputs"][name]
            or record != score["results"][name]["layouts"]["none"]
        ):
            raise ValueError("changed camera measurements")
        values[name] = (
            stats["end_m"],
            stats["scale_m"] * score["calibration"]["none"]["factor"],
        )
    misses = pick(*values["bands"])
    worst = int(np.argmax(values["bands"][0]))
    items = []
    for index in sorted(set(misses + [worst])):
        pair = {}
        for name, panel in zip(PARTS, panels, strict=True):
            row = panel.rows[index]
            pair[name] = dict(
                exposures=row["exposures"],
                endpoint_m=float(values[name][0][index]),
                radius_m=float(values[name][1][index]),
            )
        items.append(
            dict(
                index=index,
                physics=panels[0].rows[index]["physics"],
                narrow_miss=index in misses,
                worst=index == worst,
                conditions=pair,
            )
        )
    return (
        canonical(
            dict(
                format="stripe-challenge-1",
                scope="synthetic-diagnostic",
                layout="none",
                model=P.PROFILE,
                source=SCORE,
                seed=A.SEED,
                factor=score["calibration"]["none"]["factor"],
                cases=items,
            )
        )
        + b"\n"
    )


def expose(case, name, factor):
    """Reassemble a complete, no-encoder input. Store truth separately."""
    spec = S.draw(A.SEED, name, case["index"])
    inp, truth = S.acquire(spec)
    expected = case["conditions"][name]
    if case["physics"] != S.identify(
        [inp.wheel, inp.gyro, inp.start_up, inp.command, *vars(truth).values()]
    ) or expected["exposures"] != S.identify(
        [a for x in inp.frames for a in (x.left, x.right)]
    ):
        raise ValueError("drive or exposure mismatch")
    camera, mount = P.load()
    track = O.Track("none", F.PRIMARY, mount, inp.start_up, inp.frames[0], camera)
    poses = []
    for j in range(S.COUNT):
        a, b = j * 5, (j + 1) * 5
        reading = track.update(
            j + 1, inp.command[a:b], None, inp.gyro[a : b + 1], inp.frames[j + 1]
        )
        poses.append(asdict(reading.motion))
    ref = relative(truth.pose[None, 5::5], truth.pose[None, 0])[0].astype("f4")
    last = poses[-1]["pose"]
    delta = [last["x"], last["y"]] - ref[-1, :2].astype(float)
    measured = [np.linalg.norm(delta), factor * sum(x["scale"] for x in poses) * 0.1]
    if not np.allclose(
        measured, [expected["endpoint_m"], expected["radius_m"]], rtol=0, atol=2e-5
    ):
        raise ValueError("different streaming result")
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        left=np.stack([x.left for x in inp.frames]),
        right=np.stack([x.right for x in inp.frames]),
        gyro=inp.gyro,
        up=inp.start_up,
        command=inp.command,
    )
    return {
        "inputs.npz": buf.getvalue(),
        "review.json": canonical(poses) + b"\n",
        "reference.json": canonical(dict(scope="synthetic", poses=ref.tolist()))
        + b"\n",
    }


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(30)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--from-results",
        type=Path,
        nargs=4,
        metavar=("ARCHIVE", "PRIOR", "MODELS", "SCORE"),
    )
    p.add_argument("--frames", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()

    def save(k, raw):
        if a.verify:
            if k.read_bytes() != raw:
                raise ValueError("different artifact " + k.name)
        else:
            seal(k, raw)

    if a.from_results:
        archive, prior, models, score = a.from_results
        save(MANIFEST, extract(archive, prior, models, score.read_bytes()))
    raw = MANIFEST.read_bytes()
    doc = parse(raw)
    if (
        doc["source"] != SCORE
        or doc["model"] != P.PROFILE
        or doc["seed"] != A.SEED
        or doc["scope"] != "synthetic-diagnostic"
        or doc["layout"] != "none"
    ):
        raise ValueError("different case source")
    print(digest(raw), len(doc["cases"]), flush=True)
    results = {}
    for case in doc["cases"]:
        for condition in PARTS:
            files = expose(case, condition, doc["factor"])
            if a.frames:
                for k, data in files.items():
                    key = f"{case['index']:03d}/{condition}/{k}"
                    save(a.frames / key, data)
                    results[key] = digest(data)
        print(case["index"], flush=True)
    if a.frames:
        save(
            a.frames / "manifest.json",
            canonical(dict(challenge=digest(raw), files=results)) + b"\n",
        )


if __name__ == "__main__":
    main()
