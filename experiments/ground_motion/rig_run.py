"""Paired, stationary rig perturbations and independently fixed discrepancy limits."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
import argparse
import math

import cv2
import numpy as np
from rover_replay.records import parse, canonical, digest, seal
from terrain_forecast import sensor
from visual_motion import scene, render, archive, evaluate
from . import rig_check as check, plane


SEED = 450071
COUNT = 256
SURFACE = ("gravel", "bands")
CASES = (
    "normal",
    "raised",
    "pitch",
    "roll",
    "combined",
    "vertical",
    "yaw",
    "horizontal",
    "soft",
)
PRIMARY = tuple(f"{s}/{k}" for s in SURFACE for k in ("raised", "pitch"))


def perturb(optical, kind):
    cam = optical.mount
    if kind == "normal":
        return optical
    if kind == "vertical":
        return replace(optical, vertical_error=0.75)
    shifts = {
        "raised": dict(vertical_m=0.05),
        "pitch": dict(pitch=0.045),
        "roll": dict(roll=0.045),
        "combined": dict(vertical_m=0.05, pitch=0.03),
        "yaw": dict(yaw=0.08),
        "horizontal": dict(horizontal_m=0.05),
    }
    if kind not in shifts:
        raise ValueError("unknown perturbation")
    new = replace(cam, **{k: getattr(cam, k) + x for k, x in shifts[kind].items()})
    return replace(optical, mount=new)


def views(i, *, calibration):
    c = scene.draw(SEED, "compound", i)
    e = c.event()
    rig = scene.Rig(e.scene, scene.Motor(**e.motor))
    rig.reset()
    z = (
        rig.data.body("base_link").xmat.reshape(3, 3)[2].copy()
        + scene.noise(c.errors).up
    )
    soft = scene.draw(SEED, "soft", i)
    if (
        soft.event().scene != e.scene
        or soft.texture != c.texture
        or soft.errors != c.errors
        or soft.optical.mount != c.optical.mount
    ):
        raise ValueError("different motion fixture")
    for material in (*SURFACE, "blank"):
        if material == "blank" and calibration:
            continue
        optical = replace(c.optical, material=material)
        camera = render.Renderer(c.texture, optical)
        cases = ("normal",) if calibration or material == "blank" else CASES
        for k in cases:
            config = (
                replace(soft.optical, material=material)
                if k == "soft"
                else perturb(optical, k)
            )
            camera.exposure = config
            image = camera.capture(rig, 0)
            # The true support plane is computed for the independent scoring side.
            origin, _, actual = sensor.optics(rig, config.mount)
            intr = image.camera
            plane_px = -actual[2] * (intr.f_px * intr.baseline_m / origin[2])
            yield f"{material}/{k}", image, z, plane_px, config.vertical_error


def sample(i, calibration):
    data = {}
    for tag, image, up, truth, vertical in views(i, calibration=calibration):
        identity = scene.identify([image.left, image.right, up])
        readings = {k: asdict(check.observe(image, up, k)) for k in check.METHODS}
        data[tag] = dict(
            source=identity,
            truth=truth.tolist(),
            vertical=vertical,
            measurements=readings,
        )
    return dict(index=i, conditions=data)


def run(calibration):
    ids = range(COUNT) if calibration else range(COUNT, 2 * COUNT)
    rows = []
    for i in ids:
        rows.append(sample(i, calibration))
        if len(rows) % 8 == 0:
            print(
                "calibration" if calibration else "test", len(rows), COUNT, flush=True
            )
    return rows


def threshold(x):
    if any(type(v) is not float or not math.isfinite(v) or v < 0 for v in x):
        raise ValueError("invalid calibration scores")
    rank = math.ceil(0.975 * (len(x) + 1))
    if rank > len(x):
        raise ValueError("insufficient paired observations")
    return dict(n=len(x), rank=rank, limit_px=sorted(x)[rank - 1])


def limits(rows):
    result = {}
    for k in check.METHODS:
        scores = []
        for row in rows:
            d = row["conditions"]
            raw = [d[s + "/normal"]["measurements"][k]["score_px"] for s in SURFACE]
            if None not in raw:
                scores.append(max(raw))
        result[k] = threshold(scores)
    return result


def summary(rows, cutoffs):
    pairs = tuple(f"{s}/{k}" for s in SURFACE for k in CASES) + ("blank/normal",)
    if any(set(r["conditions"]) != set(pairs) for r in rows):
        raise ValueError("incomplete perturbation panel")
    values = {}
    outcomes = {}

    def stats(x):
        return evaluate.stats(np.array(x)) if x else None

    for pair in pairs:
        data = [r["conditions"][pair] for r in rows]
        record = {}
        flags = {}
        for method in check.METHODS:
            observations = [check.Result(**x["measurements"][method]) for x in data]
            classes = [x.classify(cutoffs[method]["limit_px"]) for x in observations]
            count = Counter(classes)
            flags[method] = np.array([x == "warning" for x in classes], float)
            record[method] = dict(
                warning=count["warning"],
                consistent=count["consistent"],
                unknown=count["unknown"],
                reasons=dict(Counter(x.reason for x in observations if x.reason)),
                discrepancy_px=stats(
                    [x.score_px for x in observations if x.score_px is not None]
                ),
                plane_rms_px=stats(
                    [
                        check.rms(np.subtract(x.plane, truth["truth"]))
                        for x, truth in zip(observations, data)
                        if x.plane is not None
                    ]
                ),
                vertical_abs_px=stats(
                    [
                        abs(x.vertical_px - y["vertical"])
                        for x, y in zip(observations, data)
                        if x.vertical_px is not None
                    ]
                ),
            )
        values[pair] = record
        outcomes[pair] = flags

    def compare(groups):
        score = {
            k: np.mean([outcomes[g][k] for g in groups], axis=0) for k in check.METHODS
        }
        return dict(
            warning_fraction={k: float(v.mean()) for k, v in score.items()},
            tiled_minus={
                k: evaluate.paired(score["tiled"], v)
                for k, v in score.items()
                if k != "tiled"
            },
        )

    return dict(
        n=len(rows),
        cases=values,
        primary=compare(PRIMARY),
        unchanged=compare(tuple(s + "/normal" for s in SURFACE)),
    )


def recipe():
    files = (plane, check, evaluate, check.profile, sensor)
    return dict(
        format="mount-experiment-1",
        scope="synthetic",
        seed=SEED,
        groups=COUNT,
        profile=check.profile.PROFILE,
        code={
            **archive.dependencies(),
            **{k.__name__: digest(Path(k.__file__).read_bytes()) for k in files},
            "experiment": digest(Path(__file__).read_bytes()),
        },
    )


def publish(path, value, verify):
    data = canonical(value) + b"\n"
    if verify:
        if path.read_bytes() != data:
            raise ValueError("different rig experiment")
    else:
        seal(path, data)
    print(path.name, digest(data), flush=True)
    return digest(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=("calibrate", "test"))
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(30)
    config = recipe()
    source = a.root / "calibration.json"
    if a.stage == "calibrate":
        rows = run(True)
        item = dict(recipe=config, rows=rows, limits=limits(rows))
        publish(source, item, a.verify)
        print(item["limits"])
    else:
        blob = source.read_bytes()
        calibration = parse(blob)
        rows = calibration["rows"]
        if (
            config != calibration["recipe"]
            or [x["index"] for x in rows] != list(range(COUNT))
            or calibration["limits"] != limits(rows)
            or canonical(calibration) + b"\n" != blob
        ):
            raise ValueError("different calibration reference")
        test = run(False)
        seen = {z["source"] for row in rows for z in row["conditions"].values()}
        if any(z["source"] in seen for row in test for z in row["conditions"].values()):
            raise ValueError("calibration observation reused")
        report = summary(test, calibration["limits"])
        key = publish(
            a.root / "observations.json", dict(recipe=config, rows=test), a.verify
        )
        publish(
            a.root / "results.json",
            dict(
                calibration=digest(blob),
                observations=key,
                limits=calibration["limits"],
                **report,
            ),
            a.verify,
        )
        print(report["primary"])


if __name__ == "__main__":
    main()
