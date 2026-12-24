"""Audit action-conditioned predictions from a passive camera recording.

The recorded side requests are evaluated as a known proposal. The second
proposal is explicitly hypothetical and never gets a score against the drive.
"""

from __future__ import annotations
from pathlib import Path
import argparse
import math
from zipfile import BadZipFile
import cv2
import numpy as np

import rate_review as drive
import visual_review as V
from rover_replay.records import canonical, parse, digest, natural
from visual_response import window, response, profile

PAST = 20
STEPS = 20
METHODS = ("identified", "recurrent", "blind")


def issued(raw, visual):
    """The response model assumes a held request for each 100 ms interval."""
    origin, launch, rows = drive.decode(raw)
    if (
        digest(raw) != visual["rates_sha256"]
        or launch.key != visual["key"]
        or origin != visual["origin"]
        or launch.layout != "none"
        or visual["layout"] != "none"
        or visual["camera_profile"] != V.P.PROFILE
        or visual["method"] != V.F.PRIMARY
    ):
        raise ValueError("forecast requires matched no-encoder camera inputs")
    u = np.array([k.request for k in rows[V.R.ZERO + 1 :]], float).reshape(
        -1, V.R.BLOCK, 2
    )
    if len(u) != len(visual["blocks"]) or len(u) <= PAST:
        raise ValueError(
            "need a complete measured history and at least one future request"
        )
    if not (u == u[:, :1]).all():
        raise ValueError("request changed within a 100 ms block")
    if np.max(abs(u)) > 1.2:
        raise ValueError("request out of forecast range")
    return u[:, 0].astype("f4")


def history(past, observed, method):
    """Do not pass later rows or reference data across this interface."""
    if past.shape != (PAST, 2) or len(observed) != PAST:
        raise ValueError("history must contain twenty completed intervals")
    velocity = []
    for row in observed:
        value = row["observer"][method]
        velocity.append((*value["velocity"], value["yaw_rate"]))
    return window.History(past[None], np.array(velocity, "f4")[None])


def infer(net, past, observed, proposed):
    if proposed.ndim != 2 or proposed.shape[1] != 2 or not 1 <= len(proposed) <= STEPS:
        raise ValueError("invalid proposal length")
    camera = history(past, observed, V.F.PRIMARY)
    blind = history(past, observed, "local")
    states = dict(
        identified=response.condition(camera),
        recurrent=net.condition(camera),
        blind=net.condition(blind),
    )
    proposals = np.stack((proposed, np.zeros_like(proposed)))
    paths = {k: v.predict(proposals).path for k, v in states.items()}
    # The previous input is part of the simulated response. A zero proposal
    # can have nonzero runout. It is not a stopping-distance certificate.
    return dict(
        unavailable=sum(
            not any(row["observer"][V.F.PRIMARY]["available"]) for row in observed
        ),
        as_issued={k: p[0].tolist() for k, p in paths.items()},
        hypothetical_zero={k: p[1].tolist() for k, p in paths.items()},
    )


def generate(visual, raw):
    requests = issued(raw, visual)
    net = profile.load()
    blocks = visual["blocks"]
    results = []
    for split in range(PAST, len(blocks)):
        past = slice(split - PAST, split)
        q = requests[split : split + STEPS]
        pred = infer(net, requests[past], blocks[past], q)
        results.append(
            dict(
                completed=split,
                taken_ms=blocks[split - 1]["taken_ms"],
                horizon=len(q),
                **pred,
            )
        )
    return dict(
        format="camera-forecast-1",
        origin=visual["origin"],
        scope="offline-diagnostic",
        approval=False,
        run=visual["key"],
        camera=visual["camera_profile"],
        response=profile.PROFILE,
        observations=digest(canonical(visual) + b"\n"),
        requests=digest(raw),
        units="m-m-rad",
        frame="instantaneous-forward-left",
        block_ms=100,
        history=PAST,
        proposals="issued-requests-and-hypothetical-zero",
        source=digest(Path(__file__).read_bytes()),
        windows=results,
    )


def review(root):
    visual = V.review(root)
    return generate(visual, drive.read(root / "rates.json"))


def relative(poses, i, j):
    """Transform positions to the measured origin at the forecast time."""
    x, y, yaw = poses[i]
    dx, dy, _ = poses[j] - poses[i]
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c * dx + s * dy, c * dy - s * dx, poses[j, 2] - yaw])


def errors(poses, windows, n):
    natural(n, 1, STEPS)
    sample = [v for v in windows if v["horizon"] >= n]
    if not sample:
        return None
    out = {}
    for name in METHODS:
        distances = []
        angles = []
        for w in sample:
            start = w["completed"] - 1
            ref = relative(poses, start, start + n)
            dx, dy, dt = np.subtract(w["as_issued"][name][n - 1], ref)
            distances.append(math.hypot(dx, dy))
            angles.append(abs(math.remainder(dt, math.tau)))
        out[name] = dict(
            mean_m=float(np.mean(distances)),
            peak_m=max(distances),
            mean_rad=float(np.mean(angles)),
            peak_rad=max(angles),
            score_m=float(np.mean(distances) + 0.4 * np.mean(angles)),
        )
    return dict(intervals=n, overlapping_windows=len(sample), methods=out)


def score(root, path, reference):
    visual = V.review(root)
    doc = generate(visual, drive.read(root / "rates.json"))
    raw = canonical(doc) + b"\n"
    if path.stat().st_size != len(raw) or path.read_bytes() != raw:
        raise ValueError("changed forecast")
    # Open reference bytes only after checking the entire original prediction.
    ref = drive.read(reference)
    V.compare(visual, canonical(visual) + b"\n", ref, "joined-recording-check")
    positions = np.array(
        [[f["x_m"], f["y_m"], f["yaw_rad"]] for f in parse(ref)["readings"]]
    )
    return dict(
        format="camera-forecast-score-1",
        scope="offline-diagnostic",
        approval=False,
        origin=doc["origin"],
        run=doc["run"],
        predictions=digest(raw),
        reference=digest(ref),
        evaluated="as_issued",
        errors={str(k): errors(positions, doc["windows"], k) for k in (1, 5, 10, 20)},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument("prediction", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--score", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if bool(a.reference) != bool(a.score):
        p.error("supply both --reference and --score for scoring")
    try:
        if a.reference:
            doc = score(a.recording, a.prediction, a.reference)
            key = drive.save(a.score, doc, a.verify)
        else:
            doc = review(a.recording)
            key = drive.save(a.prediction, doc, a.verify)
        print(key, doc["origin"], doc["format"])
    except (
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        OSError,
        RecursionError,
        BadZipFile,
        cv2.error,
    ) as err:
        p.error(str(err))


if __name__ == "__main__":
    main()
