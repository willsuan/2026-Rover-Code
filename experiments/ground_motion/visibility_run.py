"""Check withheld textures with a frozen stationary diagnostic."""

from __future__ import annotations
from collections import Counter
from dataclasses import replace, asdict
from pathlib import Path
import argparse
import cv2
import numpy as np

from rover_replay.records import digest
from visual_motion import scene, render
from . import rig_run as source, rig_profile as profile, consensus, visibility


COUNT = 192
START = 8192


def exposures(index):
    # Same acquisition as the earlier comparison, with two extra stress cases.
    for tag, im, up, _, _ in source.views(index, calibration=False):
        if tag.split("/")[1] in ("normal", "raised", "pitch", "combined", "soft"):
            yield tag, im, up
    c = scene.draw(source.SEED, "compound", index)
    item = c.event()
    rig = scene.Rig(item.scene, scene.Motor(**item.motor))
    rig.reset()
    up = (
        rig.data.body("base_link").xmat.reshape(3, 3)[2].copy()
        + scene.noise(c.errors).up
    )
    for name, optics in (
        ("dust", replace(c.optical, material="dust")),
        ("noisy_blank", replace(c.optical, material="blank", noise=7.0)),
    ):
        yield name, render.Renderer(c.texture, optics).capture(rig, 0), up


def collect(i, ref):
    data = {}
    history = None
    for tag, pair, up in exposures(i):
        if tag in data or (history is not None and not np.array_equal(up, history)):
            raise ValueError("unpaired stationary view")
        history = up
        result = consensus.vote(pair, up)
        value = ref.metric.score(result)
        original = (
            "unknown"
            if value is None
            else "above"
            if value > ref.cuts["whitened"]
            else "within"
        )
        support = visibility.inspect(pair)
        data[tag] = dict(
            source=scene.identify([pair.left, pair.right, up]),
            support=asdict(support),
            original=original,
            screened=original if support.informative else "unknown",
            score=value,
        )
    if len(data) != 13:
        raise ValueError("incomplete stationary trial")
    return dict(index=i, observations=data)


def summarize(rows):
    result = {}
    for key in rows[0]["observations"]:
        choices = [x["observations"][key] for x in rows]

        def count(tag):
            return dict(Counter(x[tag] for x in choices))

        result[key] = dict(
            n=len(rows),
            original=count("original"),
            screened=count("screened"),
            excluded=sum(not x["support"]["informative"] for x in choices),
            lost_warnings=sum(
                x["original"] == "above" and x["screened"] == "unknown" for x in choices
            ),
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(30)
    ref = profile.load()
    rows = []
    for k in range(START, START + COUNT):
        rows.append(collect(k, ref))
        if len(rows) % 8 == 0:
            print(len(rows), flush=True)
    report = dict(
        scope="synthetic",
        format="surface-support-1",
        recipe=source.recipe(),
        reference=profile.PROFILE,
        code=digest(Path(visibility.__file__).read_bytes()),
        scorer=digest(Path(__file__).read_bytes()),
        rows=rows,
        results=summarize(rows),
    )
    source.publish(a.output, report, a.verify)


if __name__ == "__main__":
    main()
