"""Create two receiving-camera captures from one earlier development transfer."""

from __future__ import annotations
import argparse
from pathlib import Path
import cv2 as cv
from rover_replay.records import canonical, digest

from . import demo, instrument as I, reader as R, trial as T


def fixture(folder, verify=False):
    item = T.T.fixture("matched", 0)
    readers = T.E.Readers.load()
    views = T.calibrate.unpack(item)
    scene = T.E.observe(*views, readers)
    marker = T.R.marker([5, -3])
    choice = T.R.choose(scene, marker, readers.model, "projected")
    run = I.launch(item, choice.release)
    if not T.verified(run):
        raise ValueError("unavailable development transfer")
    eyes = views[0]["cameras"]
    cases = {}
    for key in T.EXPOSURES:
        obs = I.follow(run, item.seed, key == "pulse")
        z = I.expose(run.sim, obs.window, eyes, item.seed, item.style)
        slides = T.gripper(run.result["trace"], obs)
        sha = demo.capture(folder / key, key, eyes, z, obs.timestamps(), slides, verify)
        cases[key] = dict(
            capture=sha,
            force_n=obs.force_n,
            previews=demo.preview(folder / key, eyes, z, verify),
            truth=I.labels(run, obs, marker),
        )
    return dict(
        format="development-receiving-example-v1",
        scope="synthetic",
        approval=False,
        marker_mm=marker.tolist(),
        recording=digest(canonical(run.result)),
        cases=cases,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    record = fixture(a.output, a.verify)
    print(R.save(a.output / "reference.json", canonical(record) + b"\n", a.verify))


if __name__ == "__main__":
    main()
