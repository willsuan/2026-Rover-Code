"""Attach synthetic stereo and gyro measurements to an inspectable rate replay."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
import io

import cv2
import numpy as np

from rover_replay.records import digest, natural, canonical, seal
from rover_replay import rate_stream as R
from visual_motion import scene as V, archive as A
from wheel_localization import example, tapes as T

import visual_review as review

VARIANTS = ("clean", "gap", "blind", "bands", "soft", "dust")


def scene_case(index, variant):
    case = V.draw(A.SEED, "compound" if variant == "clean" else variant, index)
    return replace(case, seed=T.FRESH)


def specimen(index, variant, layout, *, blocks=50, simulated_mount=None):
    natural(index, 0, 1023)
    natural(blocks, 1, V.COUNT)
    if variant not in VARIANTS or layout not in ("none", "six"):
        raise ValueError("fixture settings")
    rates, reference = example.make("compound", index, layout=layout)
    # The trained motion observer never receives reference positions.
    rates["blocks"] = blocks
    rates["readings"] = rates["readings"][: R.ZERO + 1 + R.BLOCK * blocks]
    reference["readings"] = reference["readings"][:blocks]
    p = R.Launch(**rates["launch"])
    case = scene_case(index, variant)
    if simulated_mount is not None:
        # Deliberate hidden perturbation. Metadata retains the reference transform.
        case = replace(case, optical=replace(case.optical, mount=simulated_mount))
    signals, _ = V.acquire(case)
    if not np.array_equal(
        signals.command[: blocks * R.BLOCK],
        np.array([x["request"] for x in rates["readings"][R.ZERO + 1 :]]),
    ):
        raise ValueError("different control history")

    # The synthetic gyro stores a corrected signal. Build 100 samples
    # conditional on a new measured zero and add that zero back to the series.
    rng = np.random.default_rng([7416591, index])
    zero = rng.normal(0, 0.003, 3)
    stationary = rng.normal(0, 0.007, (R.ZERO, 3))
    stationary += zero - stationary.mean(0)
    raw = np.concatenate((stationary, signals.gyro + zero))
    gyro = []
    for i, row in enumerate(rates["readings"]):
        gyro.append(
            dict(
                index=i,
                taken=row["taken"],
                received_ms=row["received_ms"],
                healthy=True,
                known_stationary=i <= R.ZERO,
                rad_s=raw[i].tolist(),
            )
        )

    frame_id = "left-optical"
    calibration = "synthetic-rectified-1"
    spec = dict(
        format="rectified-stereo-v1",
        origin="synthetic",
        run=p.run,
        serial="fixture-cameras",
        epoch=p.epoch,
        frame=frame_id,
        calibration=calibration,
        camera=asdict(V.MOUNT.calibration),
        observations=[],
    )
    pairs = []
    outputs = {}
    for i, pair in enumerate(signals.frames[: blocks + 1]):
        if pair is None:
            pairs.append(None)
            continue
        buf = io.BytesIO()
        np.savez_compressed(buf, left=pair.left, right=pair.right)
        payload = buf.getvalue()
        name = f"exposure-{i:04d}"
        filename = name + ".npz"
        outputs["frames/" + filename] = payload
        pairs.append(dict(sample=name, sha256=digest(payload)))
        ms = rates["readings"][R.ZERO + i * R.BLOCK]["taken"]["ms"]
        t = ms * review.MS
        spec["observations"].append(
            dict(
                sample=name,
                file=filename,
                epoch=p.epoch,
                frame=frame_id,
                calibration=calibration,
                left_ns=t,
                right_ns=t,
                ready_ns=t + 8 * review.MS,
                clock_bound_ns=500000,
            )
        )

    outputs["rates.json"] = canonical(rates) + b"\n"
    outputs["reference.json"] = canonical(reference) + b"\n"
    outputs["frames/run.json"] = canonical(spec) + b"\n"
    body = dict(
        format=review.FORMAT,
        origin="synthetic",
        run=p.run,
        epoch=p.epoch,
        source="inertial-fixture",
        calibration="body-gyro-zero-1",
        axes="forward-left-up",
        units="ms-radps-m",
        body_from_optical=V.MOUNT.body_from_optical.tolist(),
        usable_rows=V.MOUNT.usable_rows,
        up_at_rest=signals.start_up.tolist(),
        rates_sha256=digest(outputs["rates.json"]),
        camera_sha256=digest(outputs["frames/run.json"]),
        pairs=pairs,
        gyro=gyro,
    )
    outputs["body.json"] = canonical(body) + b"\n"
    return outputs


def write(root, content, *, verify=False):
    for k, raw in content.items():
        path = root / k
        if verify:
            if path.read_bytes() != raw:
                raise ValueError("different fixture " + k)
        else:
            seal(path, raw)
    return digest(content["body.json"])


def main():
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--index", type=int, default=357)
    p.add_argument("--variant", choices=VARIANTS, default="clean")
    p.add_argument("--layout", choices=("none", "six"), default="none")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    print(write(a.root, specimen(a.index, a.variant, a.layout), verify=a.verify))


if __name__ == "__main__":
    main()
