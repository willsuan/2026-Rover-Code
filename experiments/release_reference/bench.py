"""Time release reference checks from decoded measurements, rotating call order."""

from __future__ import annotations
import argparse
from pathlib import Path
import cv2 as cv
from grip_recourse.bench import timed, describe
from optical_release import reader as R
from rover_replay.records import canonical, digest

from . import trial as T, observer as A, fixture as F, portable

METHODS = ("raw", "arm_only", "checked", "independent", "fallback", "portable")


def call(inputs, method):
    if method == "portable":
        data = portable.observe(*inputs)
        return data["decision"], data["frames"]
    review = A.Review(*inputs)
    return review.decide(method), review.frames


def verify(a, frames, reference, method):
    b = reference["methods"]["fallback" if method == "portable" else method]
    if any(a[k] != b[k] for k in ("state", "reason", "radius_mm")) or (
        a["frame"] is None
    ) != (b["frame"] is None):
        raise ValueError("timed method changed the response")
    if a["frame"] is not None:
        x = frames[a["frame"]]
        y = reference["frames"][b["frame"]]
        if any(
            canonical(x[k]) != canonical(y[k])
            for k in ("pose", "change", "distance_mm")
        ):
            raise ValueError("timed method used a different frame")


def timing(rows, b, pilot, profile):
    keys = ("nominal", "both")
    times = {k: {m: [] for m in METHODS} for k in keys}
    indices = []
    for expected in rows:
        if not expected["observed"]:
            continue
        i = expected["index"]
        item = T.fixture("matched", i, pilot)
        plan, choice, views = T.O.approach(item, b)
        run = T.I.launch(item, choice.release)
        obs = T.T.follow(run, item.seed)
        eyes = views[0]["cameras"]
        z = F.scalar.expose(run.sim, obs.window, eyes, item.seed, item.style)
        read = expected["measurements"][T.RAW]
        if digest(z.astype("<f4", copy=False).tobytes()) != read["depth"] or canonical(
            plan
        ) != canonical(expected["plan"]):
            raise ValueError("different receiving measurements")
        order = keys[:: (-1 if len(indices) % 2 else 1)]
        for key, cameras, gray, q, _ in F.windows(
            run.sim, obs.window[-1][1], eyes, z, item.seed, keys=order
        ):
            record = expected["observed"][key]
            if T.sensor_key(cameras, gray, q) != record["sensors"]:
                raise ValueError("different reference evidence")
            inputs = (cameras, z, read["slides"], gray, q, plan["marker_mm"], profile)
            if not indices:
                for m in METHODS:
                    call(inputs, m)
            shift = len(indices) % len(METHODS)
            for name in METHODS[shift:] + METHODS[:shift]:
                (answer, frames), values = timed(lambda: call(inputs, name))
                verify(answer, frames, record["review"], name)
                times[key][name].append(values)
        indices.append(i)
        if len(indices) == (3 if pilot else 18):
            break
    if not indices:
        raise ValueError("no observed post-release windows")
    return dict(
        indices=indices,
        times={
            key: {k: describe(v) for k, v in rows.items()}
            for key, rows in times.items()
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    b = T.O.E.Readers.load()
    profile = A.Profile.issued()
    rows, archive = T.load(a.root, "matched", b, a.pilot, profile)
    doc = dict(
        format="receiving-reference-clocks-v1",
        scope="synthetic",
        approval=False,
        pilot=a.pilot,
        archive=archive,
        bench=digest(Path(__file__).read_bytes()),
        **timing(rows, b, a.pilot, profile),
    )
    print(R.save(a.output, canonical(doc) + b"\n", False), doc["times"])


if __name__ == "__main__":
    main()
